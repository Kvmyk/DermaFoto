from __future__ import annotations

import io
import os
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

load_dotenv()

app = FastAPI(title="DermaVision API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASSIFICATION_CONFIDENCE_THRESHOLD = float(
    os.getenv("DERMAVISION_CLASSIFICATION_THRESHOLD", "0.65")
)
CLASSIFICATION_MARGIN_THRESHOLD = float(
    os.getenv("DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD", "0.1")
)
DETECTION_CONFIDENCE_THRESHOLD = float(
    os.getenv("DERMAVISION_DETECTION_THRESHOLD", "0.45")
)
MODEL_PATH = os.getenv("DERMAVISION_MODEL_PATH", "best.pt")
model: YOLO | None = None

if os.path.exists(MODEL_PATH):
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
else:
    print(
        "Model file not found. Set DERMAVISION_MODEL_PATH or copy your trained "
        "weights file to backend/best.pt"
    )

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    print("GEMINI_API_KEY not found in .env. LLM features are disabled.")


class Detection(BaseModel):
    label: str
    confidence: float
    box: list[float]
    description: str | None = None


class ClassificationPrediction(BaseModel):
    label: str
    confidence: float


class AnalysisResponse(BaseModel):
    mode: str
    uncertain: bool
    threshold: float
    global_uncertain: bool = False
    reasons: list[str] = []
    detections: list[Detection]
    top_predictions: list[ClassificationPrediction]


class DescriptionRequest(BaseModel):
    label: str


@app.get("/")
def read_root() -> dict[str, str]:
    return {"status": "DermaVision API is running"}


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)) -> AnalysisResponse:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Upload best.pt and restart backend.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        results = model(image)
        detections: list[Detection] = []
        top_predictions: list[ClassificationPrediction] = []
        reasons: list[str] = []
        mode = "classification"
        global_uncertain = False

        stage_a_boxes: list[Detection] = []
        classification_from_full_image: list[ClassificationPrediction] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    conf = float(box.conf[0])
                    if conf < DETECTION_CONFIDENCE_THRESHOLD:
                        continue
                    class_id = int(box.cls[0])
                    label = str(model.names[class_id])
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    stage_a_boxes.append(
                        Detection(label=label, confidence=conf, box=xyxy)
                    )

            probs: Any = getattr(result, "probs", None)
            if probs is not None and probs.data is not None:
                probs_list = probs.data.tolist()
                indexed = list(enumerate(probs_list))
                indexed.sort(key=lambda item: item[1], reverse=True)
                for class_id, conf in indexed[:3]:
                    classification_from_full_image.append(
                        ClassificationPrediction(
                            label=str(model.names[int(class_id)]),
                            confidence=float(conf),
                        )
                    )
            break

        # Stage A: lesion gate
        if stage_a_boxes:
            mode = "detection"
            detections = sorted(
                stage_a_boxes, key=lambda det: det.confidence, reverse=True
            )
            return AnalysisResponse(
                mode=mode,
                uncertain=False,
                threshold=CLASSIFICATION_CONFIDENCE_THRESHOLD,
                global_uncertain=False,
                reasons=[],
                detections=detections,
                top_predictions=[],
            )

        # No lesion detected in Stage A -> abstain globally.
        global_uncertain = True
        reasons.append("no_lesion_detected")

        # Fallback: if model is classification-only, still provide top-3 predictions
        # for transparency, but keep global_uncertain=true so UI can abstain.
        top_predictions = classification_from_full_image
        uncertain = True
        if top_predictions:
            top1 = top_predictions[0].confidence
            top2 = top_predictions[1].confidence if len(top_predictions) > 1 else 0.0
            margin = top1 - top2
            if top1 < CLASSIFICATION_CONFIDENCE_THRESHOLD:
                reasons.append("low_classification_confidence")
            if margin < CLASSIFICATION_MARGIN_THRESHOLD:
                reasons.append("low_classification_margin")

        return AnalysisResponse(
            mode=mode,
            uncertain=uncertain,
            threshold=CLASSIFICATION_CONFIDENCE_THRESHOLD,
            global_uncertain=global_uncertain,
            reasons=reasons,
            detections=[],
            top_predictions=top_predictions,
        )
    except HTTPException:
        raise
    except Exception as exc:
        print(f"Error analyzing image: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/explain")
async def explain_condition(request: DescriptionRequest) -> dict[str, str]:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Gemini API key not configured")

    try:
        model_gemini = genai.GenerativeModel("gemini-2.5-flash-lite")
        prompt = (
            f"Jestes asystentem dermatologicznym. Wykryta zmiana to '{request.label}'. "
            "Napisz krotki, spokojny opis (max 3 zdania), bez stawiania diagnozy, "
            "z sugestia konsultacji z lekarzem dermatologiem."
        )
        response = model_gemini.generate_content(prompt)
        return {"description": response.text}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini error: {exc}") from exc
