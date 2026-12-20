# 🌹 Rose Leaf Disease AI

[![Live Demo — Render](https://img.shields.io/badge/Live%20Demo-Render-059669?style=for-the-badge)](https://rose-leaf-disease-ai.onrender.com/)
[![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-eab308?style=for-the-badge)](https://huggingface.co/spaces/parvez-kabir/rose-leaf-disease-detection)

- **Live Demo (Render):** https://rose-leaf-disease-ai.onrender.com/
- **Hugging Face Space:** https://huggingface.co/spaces/parvez-kabir/rose-leaf-disease-detection

A **production-grade, lightweight deep learning web application** for automatic rose leaf disease diagnosis using **MobileNetV2**, **Grad-CAM AI Markings**, and a **bilingual AI Disease Assistant** powered by **Google Gemini**, built with **FastAPI** and a **Light Botanical SaaS** interface.

<!-- Replace assets/ui-preview.png once the new Light Botanical UI screenshot is added -->
![Rose Leaf Disease AI — Light Botanical UI](assets/ui-preview.png)

---

## 📌 Project Overview & Key Features

Early detection of plant leaf diseases is essential for improving crop yield and reducing economic loss. This application combines computer vision with explainable AI and conversational plant-care guidance:

* **Instant 5-Class Diagnosis (`POST /predict`):** Lightweight **MobileNetV2** classifier with confidence percentage, animated confidence meter, and a **Low-Confidence Warning** when confidence is below **60%**.
* **AI Markings (Explainable Grad-CAM):** Generates dynamic, high-contrast circular annotations with double-stroke halos, pointer lines, and disease-specific callout badges highlighting where the model focused on the leaf. Users can toggle between **Original** and **AI Markings** right in the preview.
* **AI Disease Assistant (`POST /chat`):** Context-aware chat panel powered by **Google Gemini** (`google-genai`, with optional **OpenAI** fallback) that automatically receives the detected disease, confidence score, and conversation history—supporting **English**, **বাংলা (Bangla)**, and **Banglish**.
* **Light Botanical SaaS UI:** Responsive two-panel workspace with drag-and-drop image upload, starter prompt cards, formatted markdown replies, copy-to-clipboard, and clean mobile stacking.

---

## 🧠 Dataset Details

* **Total Images:** 2,457
* **Source:** Collected from *Savar, Gilap Gram*
* **Number of Classes:** 5

### 🌿 Class Names (Model Index Order)

| Index | Class Name |
| :---: | --- |
| `0` | `Black Spot` |
| `1` | `Downy Mildew` |
| `2` | `Dry Leaf` |
| `3` | `Healthy leaf` |
| `4` | `Insect Hole` |

---

## 🏗️ Model Architecture & Selection

Multiple lightweight CNN models were evaluated:

* ResNet18
* MobileNetV2
* ShuffleNet
* SqueezeNet
* EfficientNetB0

### ✅ Why MobileNetV2?

MobileNetV2 was selected due to its **optimal balance between accuracy, speed, and memory footprint**:

* **Test Accuracy:** 98.17%
* **Precision:** 98.34%
* **Recall:** 98.17%
* **F1-score:** 98.15%
* **Parameters:** 2.23 million
* **Model Size:** 8.64 MB

---

## 🖥️ System Architecture

```text
Browser (Light Botanical UI — templates/index.html + static/style.css)
   │
   ├── POST /predict (multipart image) ──▶ FastAPI (app.py)
   │                                          ├── MobileNetV2 (.pth) → class + confidence
   │                                          └── Grad-CAM (features[-1]) → AI Markings PNG
   │
   ├── POST /chat (JSON + history) ──────▶ FastAPI (app.py)
   │                                          └── Google Gemini (or optional OpenAI)
   │
   └── GET /health ──────────────────────▶ {"status": "API is running"}
```

---

## 📂 Project Structure

```text
Rose_Leaf_Disease_AI/
│
├── app.py                  # FastAPI app, MobileNetV2 inference, Grad-CAM AI Markings & /chat
├── models/
│   └── mobilenetv2_final.pth
├── static/
│   └── style.css           # Light Botanical SaaS styles
├── templates/
│   └── index.html          # Two-panel diagnosis + AI chat UI
├── Dockerfile              # CPU-only PyTorch image with dynamic $PORT
├── .dockerignore
├── .env.example            # Environment variable template (no real keys)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

* **Deep Learning & Explainability:** PyTorch (CPU), TorchVision, MobileNetV2, Grad-CAM, NumPy, Pillow
* **AI Assistant:** Google Gemini SDK (`google-genai`), OpenAI SDK (`openai`, optional fallback)
* **Backend:** FastAPI, Uvicorn, Jinja2, Python-Multipart, `python-dotenv`
* **Frontend:** HTML5, CSS3 (Light Botanical SaaS), Vanilla JS
* **Deployment:** Docker, Render, Hugging Face Spaces

---

## 🚀 How to Run Locally

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Parvez-kabir/Rose_Leaf_Disease_AI.git
cd Rose_Leaf_Disease_AI
```

### 2️⃣ Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3️⃣ Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key (and optionally an OpenAI key):

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional: override default Gemini model (default: gemini-2.5-flash)
# GEMINI_MODEL=gemini-2.5-flash
OPENAI_API_KEY=your_openai_api_key_here
```

### 4️⃣ Run the Application

```bash
uvicorn app:app --reload --port 8000
```

Open in your browser:

```text
http://127.0.0.1:8000
```

### 🐳 Run with Docker (Optional)

```bash
docker build -t rose-leaf-ai .
docker run -p 7860:7860 --env-file .env rose-leaf-ai
```

Then open `http://127.0.0.1:7860`.

---

## 🌐 Deployment

### Render (Docker Web Service)
* **Runtime:** Docker (`Dockerfile` installs CPU-only PyTorch wheels to stay lightweight for Render Free Tier's 512 MB RAM and 0.1 vCPU).
* **Port Binding:** Uses `CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]` so Render's dynamic `$PORT` works automatically.
* **Health Check Path:** `/health` (`GET /health` returns `{"status": "API is running"}`).
* **Environment Variables:** Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, `OPENAI_API_KEY`, or `CHAT_PROVIDER`) in Render's **Environment** settings.

### Hugging Face Spaces
* **SDK:** Docker (exposes port `7860`, which the `CMD` fallback uses automatically when `$PORT` is unset).
* **Secrets:** Add `GEMINI_API_KEY` in **Settings → Variables and secrets**.

---

## 📊 Results Summary

| Metric        | Value   |
| ------------- | ------- |
| Test Accuracy | 98.17%  |
| Precision     | 98.34%  |
| Recall        | 98.17%  |
| F1-score      | 98.15%  |
| Model Size    | 8.64 MB |
| Parameters    | 2.23M   |

---

## 🔮 Future Work

* Extend dataset with more rose varieties and disease stages
* Convert model to ONNX / TensorRT for edge deployment
* Mobile app integration

---

## 👨‍💻 Author & Contributors

**Author:**
* **Md. Parvez Kabir** — BSc in Computer Science & Engineering, Daffodil International University

**Contributors:**
* **Anukul Chandra** (`Anukul-Chandra`) — AI Disease Assistant (`POST /chat`), Light Botanical SaaS UI, Grad-CAM AI Markings, and Render deployment optimization

---

## 📜 License

This project is intended for **research and educational purposes**.

---

⭐ If you find this project helpful, consider giving it a star on GitHub!
