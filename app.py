import base64
import io
import logging
import os
from typing import List, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel, Field

from torchvision import transforms, models

load_dotenv()
logger = logging.getLogger(__name__)
torch.set_num_threads(1)

app = FastAPI(title="Rose Leaf Disease Detection API")

# ------------------ Static & Templates ------------------
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ------------------ CLASS NAMES ------------------6
CLASS_NAMES = [
    "Black Spot",
    "Downy Mildew",
    "Dry Leaf",
    "Healthy leaf",
    "Insect Hole"
]

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------ Model Load ------------------
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load("models/mobilenetv2_final.pth", map_location=device))
model.to(device)
model.eval()

# ------------------ Transforms ------------------
test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ------------------ Home Page ------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")
    
DISEASE_CALLOUT_LABELS = {
    "Black Spot": [
        "Black Spot Lesion (Primary Infection)",
        "Active Fungal Center",
        "Chlorotic Margin / Yellowing",
    ],
    "Downy Mildew": [
        "Downy Mildew Lesion",
        "Spreading Infection",
        "Leaf Discoloration",
    ],
    "Dry Leaf": [
        "Desiccated Tissue",
        "Necrosis / Dry Margin",
        "Moisture Stress Area",
    ],
    "Insect Hole": [
        "Insect Feeding Hole",
        "Pest Damage Margin",
        "Chewed Leaf Tissue",
    ],
    "Healthy leaf": [
        "Healthy Leaf Tissue / No active pathogens detected",
    ],
}


def _pil_to_data_url(pil_img: Image.Image) -> str:
    """Encode a PIL Image as a base64 PNG data URL."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _load_annotation_font(size: int) -> ImageFont.ImageFont:
    """Load a crisp TrueType font if available, falling back to Pillow default."""
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _find_activation_spots(cam_np: np.ndarray, max_spots: int = 3) -> list[tuple[int, int, float]]:
    """Extract up to `max_spots` distinct (x, y, score) centers via greedy peak suppression."""
    h, w = cam_np.shape
    work = cam_np.copy()
    suppress_r = max(18, int(min(h, w) * 0.24))
    yy, xx = np.ogrid[:h, :w]

    spots: list[tuple[int, int, float]] = []
    for i in range(max_spots):
        cy, cx = np.unravel_index(np.argmax(work), work.shape)
        peak_val = float(work[cy, cx])
        if i > 0 and peak_val < 0.50:
            break
        spots.append((int(cx), int(cy), peak_val))
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= suppress_r ** 2
        work[mask] = 0.0

    return spots


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 6) -> bool:
    return not (
        a[2] + pad < b[0]
        or a[0] - pad > b[2]
        or a[3] + pad < b[1]
        or a[1] - pad > b[3]
    )


def pick_contrast_color(
    rgb_image: Image.Image,
    cx: int,
    cy: int,
    radius: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Sample local ring pixels and return (foreground_rgba, halo_rgba) with high contrast."""
    arr = np.asarray(rgb_image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape

    outer_r = max(8, int(radius * 1.25))
    inner_r = max(4, int(radius * 0.75))
    y0, y1 = max(0, cy - outer_r), min(h, cy + outer_r + 1)
    x0, x1 = max(0, cx - outer_r), min(w, cx + outer_r + 1)

    patch = arr[y0:y1, x0:x1]
    if patch.size == 0:
        return (244, 63, 94, 245), (255, 255, 255, 215)

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    ring_mask = (dist_sq >= inner_r ** 2) & (dist_sq <= outer_r ** 2)
    sampled = patch[ring_mask] if np.any(ring_mask) else patch.reshape(-1, 3)

    mean_r, mean_g, mean_b = sampled.mean(axis=0)
    luminance = 0.2126 * mean_r + 0.7152 * mean_g + 0.0722 * mean_b

    dark_halo = (15, 23, 42, 205)
    light_halo = (255, 255, 255, 215)

    # Dark / brown / necrotic spot area
    if luminance < 95:
        if luminance < 65:
            return (255, 255, 255, 245), dark_halo
        return (16, 185, 129, 245), dark_halo

    # Yellow / orange / warm bright area (high R & G, lower B)
    if mean_r > 135 and mean_g > 105 and mean_b < min(mean_r, mean_g) * 0.78:
        if luminance > 185:
            return (37, 99, 235, 245), light_halo
        return (6, 182, 212, 245), dark_halo

    # Green leaf area (dominant G)
    if mean_g > mean_r + 10 and mean_g > mean_b + 10:
        return (244, 63, 94, 245), light_halo

    # Neutral / other bright or mid-tone regions
    if luminance >= 140:
        return (37, 99, 235, 245), light_halo
    return (6, 182, 212, 245), dark_halo


def generate_gradcam_overlay(
    target_model: nn.Module,
    input_tensor: torch.Tensor,
    original_pil_image: Image.Image,
    target_class_idx: int,
    predicted_class: Optional[str] = None,
) -> str:
    """Generate diagnostic circular callout annotations from Grad-CAM activations."""
    activations = None
    gradients = None

    def forward_hook(_module, _inp, output):
        nonlocal activations
        activations = output

    def backward_hook(_module, _grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]

    target_layer = target_model.features[-1]
    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        target_model.eval()
        target_model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            x_grad = input_tensor.detach().clone().requires_grad_(True)
            output = target_model(x_grad)
            score = output[0, target_class_idx]
            score.backward()

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Work between 560px and 640px on the longer side for fast CPU inference & bounded RAM
        orig_rgb = original_pil_image.convert("RGB")
        orig_w, orig_h = orig_rgb.size
        max_dim = max(orig_w, orig_h)
        if max_dim > 640:
            scale = 640.0 / max_dim
        elif max_dim < 560:
            scale = 560.0 / max_dim
        else:
            scale = 1.0
        work_w, work_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        work_img = orig_rgb.resize((work_w, work_h), Image.Resampling.LANCZOS) if scale != 1.0 else orig_rgb.copy()

        cam = F.interpolate(cam, size=(work_h, work_w), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        class_label = predicted_class or CLASS_NAMES[target_class_idx]
        is_healthy = class_label == "Healthy leaf"
        labels = DISEASE_CALLOUT_LABELS.get(class_label, [f"{class_label} (Active Region)"])
        max_spots = 1 if is_healthy else min(3, len(labels))
        spots = _find_activation_spots(cam_np, max_spots=max_spots)

        # Subtle localized highlight tint only around high-activation regions
        if not is_healthy:
            highlight_alpha = np.clip((cam_np - 0.45) / 0.55, 0.0, 1.0) * 0.24
            tint = np.zeros((work_h, work_w, 3), dtype=np.float32)
            tint[..., 0] = 225.0
            tint[..., 1] = 29.0
            tint[..., 2] = 72.0
            base_arr = np.asarray(work_img, dtype=np.float32)
            blended_arr = base_arr * (1.0 - highlight_alpha[..., None]) + tint * highlight_alpha[..., None]
            work_img = Image.fromarray(np.clip(blended_arr, 0, 255).astype(np.uint8))

        base_rgba = work_img.convert("RGBA")
        overlay = Image.new("RGBA", (work_w, work_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        min_dim = min(work_w, work_h)
        font_size = max(13, int(min_dim * 0.024))
        badge_font = _load_annotation_font(font_size)
        header_font = _load_annotation_font(max(12, int(font_size * 0.92)))

        margin = max(14, int(min_dim * 0.03))
        top_reserve = margin + font_size + 24
        placed_boxes: list[tuple[int, int, int, int]] = []

        # Top-left corner "AI Markings" pill
        corner_text = "AI Markings"
        c_bbox = draw.textbbox((0, 0), corner_text, font=header_font)
        cw, ch = c_bbox[2] - c_bbox[0], c_bbox[3] - c_bbox[1]
        dot_r = 4
        pill_w = cw + dot_r * 2 + 24
        pill_h = ch + 14
        pill_box = (margin, margin, margin + pill_w, margin + pill_h)
        draw.rounded_rectangle(pill_box, radius=pill_h // 2, fill=(15, 23, 42, 215), outline=(255, 255, 255, 75), width=1)
        dot_cx = margin + 11 + dot_r
        dot_cy = margin + pill_h // 2
        draw.ellipse((dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r), fill=(16, 185, 129, 255))
        draw.text((dot_cx + dot_r + 7, margin + (pill_h - ch) // 2 - c_bbox[1]), corner_text, font=header_font, fill=(248, 250, 252, 255))
        placed_boxes.append(pill_box)

        for idx, (cx, cy, _score) in enumerate(spots):
            label_text = labels[min(idx, len(labels) - 1)]
            if is_healthy:
                rx = max(36, int(min_dim * 0.14))
                ry = max(30, int(min_dim * 0.11))
            elif idx == 0:
                rx = max(34, int(min_dim * 0.12))
                ry = max(28, int(min_dim * 0.10))
            else:
                rx = max(26, int(min_dim * 0.095))
                ry = max(22, int(min_dim * 0.08))

            ring_color, halo_color = pick_contrast_color(work_img, cx, cy, max(rx, ry))

            # 2-layer double-stroke ring (underlay halo + crisp 3px foreground)
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=halo_color, width=6)
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=ring_color, width=3)

            # Measure callout badge (includes left accent dot)
            t_bbox = draw.textbbox((0, 0), label_text, font=badge_font)
            tw, th = t_bbox[2] - t_bbox[0], t_bbox[3] - t_bbox[1]
            accent_dot_r = 4
            pad_x, pad_y = 11, 8
            dot_gap = 8
            bw = pad_x + accent_dot_r * 2 + dot_gap + tw + pad_x
            bh = th + pad_y * 2

            # Choose non-obstructive side for badge
            place_right = cx < work_w * 0.52
            offset_x = rx + 26 if place_right else -(rx + 26 + bw)
            bx0 = max(margin, min(work_w - margin - bw, cx + offset_x))
            by0 = max(top_reserve, min(work_h - margin - bh, cy - bh // 2 + (idx - 1) * 14))
            badge_box = (bx0, by0, bx0 + bw, by0 + bh)

            # Nudge vertically if overlapping any existing box
            for _ in range(8):
                if not any(_boxes_overlap(badge_box, existing) for existing in placed_boxes):
                    break
                step = bh + 10
                if by0 + step + bh <= work_h - margin:
                    by0 += step
                elif by0 - step >= top_reserve:
                    by0 -= step
                else:
                    break
                badge_box = (bx0, by0, bx0 + bw, by0 + bh)

            placed_boxes.append(badge_box)

            # Compute leader line from ring perimeter toward badge edge
            badge_cx = (badge_box[0] + badge_box[2]) / 2.0
            badge_cy = (badge_box[1] + badge_box[3]) / 2.0
            dx = badge_cx - cx
            dy = badge_cy - cy
            angle = float(np.arctan2(dy, dx))
            anchor_x = int(round(cx + rx * np.cos(angle)))
            anchor_y = int(round(cy + ry * np.sin(angle)))

            target_x = badge_box[0] if badge_cx >= cx else badge_box[2]
            target_y = int(round(badge_cy))

            # 2-layer leader line + haloed anchor dot
            draw.line([(anchor_x, anchor_y), (target_x, target_y)], fill=halo_color, width=5)
            draw.line([(anchor_x, anchor_y), (target_x, target_y)], fill=ring_color, width=2)
            halo_dot_r = 6
            dot_rad = 4
            draw.ellipse(
                (anchor_x - halo_dot_r, anchor_y - halo_dot_r, anchor_x + halo_dot_r, anchor_y + halo_dot_r),
                fill=halo_color,
            )
            draw.ellipse(
                (anchor_x - dot_rad, anchor_y - dot_rad, anchor_x + dot_rad, anchor_y + dot_rad),
                fill=ring_color,
            )

            # Draw rounded callout badge with matching left accent dot
            draw.rounded_rectangle(
                badge_box,
                radius=9,
                fill=(15, 23, 42, 224),
                outline=ring_color,
                width=2,
            )
            b_dot_cx = badge_box[0] + pad_x + accent_dot_r
            b_dot_cy = badge_box[1] + bh // 2
            draw.ellipse(
                (b_dot_cx - accent_dot_r, b_dot_cy - accent_dot_r, b_dot_cx + accent_dot_r, b_dot_cy + accent_dot_r),
                fill=ring_color,
            )
            draw.text(
                (b_dot_cx + accent_dot_r + dot_gap, badge_box[1] + pad_y - t_bbox[1]),
                label_text,
                font=badge_font,
                fill=(248, 250, 252, 255),
            )

        annotated_rgb = Image.alpha_composite(base_rgba, overlay).convert("RGB")
        return _pil_to_data_url(annotated_rgb)
    except Exception as exc:
        logger.exception("Diagnostic annotation rendering failed, falling back to original image: %s", exc)
        return _pil_to_data_url(original_pil_image)
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        target_model.zero_grad(set_to_none=True)


# ------------------ Prediction API ------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Preprocess
        x = test_tf(img).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            out = model(x)
            prob = torch.softmax(out, dim=1)
            conf, idx = torch.max(prob, dim=1)

        predicted_class = CLASS_NAMES[idx.item()]
        confidence = float(conf.item())

        heatmap = None
        try:
            heatmap = generate_gradcam_overlay(model, x, img, idx.item(), predicted_class)
        except Exception as cam_err:
            logger.exception("Grad-CAM generation failed: %s", cam_err)
            heatmap = _pil_to_data_url(img)

        return {
            "success": True,
            "class": predicted_class,
            "confidence": round(confidence, 4),
            "heatmap": heatmap,
        }

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }


@app.get("/health")
async def health():
    return {"status": "API is running"}


# ------------------ Gemini Chat API ------------------
MAX_CHAT_HISTORY_MESSAGES = 16  # Up to 8 user/model turns


class ChatHistoryItem(BaseModel):
    role: Literal["user", "model"]
    text: str


class ChatRequest(BaseModel):
    message: str
    disease_class: Optional[str] = None
    confidence: Optional[float] = None
    history: List[ChatHistoryItem] = Field(default_factory=list)


def _build_chat_system_instruction(
    disease_class: Optional[str],
    confidence: Optional[float],
) -> str:
    """Build the system instruction for the rose leaf plant-care assistant."""
    detected = disease_class.strip() if disease_class and disease_class.strip() else "Not yet detected"

    if confidence is not None:
        conf_ratio = confidence / 100.0 if confidence > 1.0 else confidence
        conf_display = f"{conf_ratio * 100:.2f}%"
        low_confidence_note = (
            "YES (confidence < 60%): Clearly mention that the detection is uncertain "
            "and suggest uploading a clearer, well-lit, close-up photo of a single rose leaf."
            if conf_ratio < 0.60
            else "NO (confidence >= 60%)"
        )
    else:
        conf_display = "Not available"
        low_confidence_note = "No confidence score provided."

    return f"""You are a helpful, careful plant-care assistant specializing in rose leaf diseases.

CURRENT DIAGNOSIS CONTEXT:
- Detected Disease / Condition: {detected}
- Model Confidence: {conf_display}
- Low Confidence Warning: {low_confidence_note}
- Supported Model Classes: Black Spot, Downy Mildew, Dry Leaf, Healthy leaf, Insect Hole

INSTRUCTIONS:
1. Use the detected disease and confidence above as context so follow-up questions (for example, "eta kivabe thik korbo?") refer to the detected condition.
   - If Detected Condition is "Healthy leaf", reassure the user and focus on preventive care.
   - If Low Confidence Warning is YES, clearly state that the detection is uncertain and recommend uploading a clearer leaf photo before acting on the result.
   - If no disease has been detected yet, answer general rose care questions and invite the user to upload a rose leaf image for classification.
2. Language matching:
   - Reply in Bangla for Bangla or Banglish (Romanized Bangla) questions.
   - Reply in English for English questions.
3. Practical advice & safety:
   - Give practical, careful treatment, cultural care, and prevention advice (causes, symptoms, pruning, watering, airflow, sanitation).
   - Do NOT give overconfident or exact chemical pesticide/fungicide dosages or mixing ratios; advise the user to follow product labels and check local agricultural guidance for exact doses.
4. Scope & formatting:
   - Stay focused on rose leaf diseases and rose plant care. Politely redirect unrelated questions back to rose plant health.
   - Keep responses concise, structured, and easy to read in a chat panel."""


def _is_configured_key(value: Optional[str]) -> bool:
    """Return True if an API key env var is set and not a placeholder."""
    if not value:
        return False
    stripped = value.strip()
    placeholders = {
        "your_api_key_here",
        "your_key_here",
        "your_gemini_api_key_here",
        "your_openai_api_key_here",
    }
    return bool(stripped) and stripped not in placeholders


@app.post("/chat")
async def chat(payload: ChatRequest):
    user_message = payload.message.strip()
    if not user_message:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": "Message cannot be empty."},
        )

    provider = (os.getenv("CHAT_PROVIDER") or "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if provider == "openai":
        use_openai = True
    elif provider == "gemini":
        use_openai = False
    else:
        use_openai = _is_configured_key(openai_key) and not _is_configured_key(gemini_key)

    system_instruction = _build_chat_system_instruction(
        payload.disease_class,
        payload.confidence,
    )
    recent_history = payload.history[-MAX_CHAT_HISTORY_MESSAGES:]

    if use_openai:
        if not _is_configured_key(openai_key):
            return JSONResponse(
                status_code=503,
                content={
                    "success": False,
                    "message": "OPENAI_API_KEY is not configured on the server.",
                },
            )

        messages = [{"role": "system", "content": system_instruction}]
        for item in recent_history:
            text = item.text.strip()
            if text:
                openai_role = "assistant" if item.role == "model" else "user"
                messages.append({"role": openai_role, "content": text})
        messages.append({"role": "user", "content": user_message})

        openai_model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()

        try:
            client = OpenAI(api_key=openai_key.strip())
            completion = client.chat.completions.create(
                model=openai_model,
                messages=messages,
            )
            reply_text = (completion.choices[0].message.content or "").strip()
            if not reply_text:
                return JSONResponse(
                    status_code=502,
                    content={
                        "success": False,
                        "message": "The assistant returned an empty response. Please try again.",
                    },
                )
            return {"success": True, "reply": reply_text}
        except Exception as exc:
            logger.exception("OpenAI chat request failed: %s", exc)
            return JSONResponse(
                status_code=502,
                content={
                    "success": False,
                    "message": "Failed to get a response from OpenAI. Please try again later.",
                },
            )

    if not _is_configured_key(gemini_key):
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "message": "GEMINI_API_KEY is not configured on the server.",
            },
        )

    contents: List[types.Content] = []
    for item in recent_history:
        text = item.text.strip()
        if text:
            contents.append(
                types.Content(
                    role=item.role,
                    parts=[types.Part.from_text(text=text)],
                )
            )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    )

    model_name = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()

    try:
        client = genai.Client(api_key=gemini_key.strip())
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
            ),
        )
        reply_text = (response.text or "").strip()
        if not reply_text:
            return JSONResponse(
                status_code=502,
                content={
                    "success": False,
                    "message": "The assistant returned an empty response. Please try again.",
                },
            )
        return {"success": True, "reply": reply_text}
    except Exception as exc:
        logger.exception("Gemini chat request failed: %s", exc)
        return JSONResponse(
            status_code=502,
            content={
                "success": False,
                "message": "Failed to get a response from Gemini. Please try again later.",
            },
        )
