import io
import logging
import os
from typing import List, Literal, Optional

import torch
import torch.nn as nn
from PIL import Image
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
    return templates.TemplateResponse("index.html", {"request": request})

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

        return {
            "success": True,
            "class": predicted_class,
            "confidence": round(confidence, 4)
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
    return bool(stripped) and stripped not in {"your_api_key_here", "your_key_here"}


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
