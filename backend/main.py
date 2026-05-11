from __future__ import annotations

import io
import os
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field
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
DETECTION_MODEL_PATH = os.getenv("DERMAVISION_DETECTION_MODEL_PATH", "best.pt")
CLASSIFICATION_MODEL_PATH = os.getenv(
    "DERMAVISION_CLASSIFICATION_MODEL_PATH", "best_ham.pt"
)
det_model: YOLO | None = None
cls_model: YOLO | None = None

if os.path.exists(DETECTION_MODEL_PATH):
    print(f"Loading detection model: {DETECTION_MODEL_PATH}")
    det_model = YOLO(DETECTION_MODEL_PATH)
else:
    print(
        "Detection model file not found. Set DERMAVISION_DETECTION_MODEL_PATH or copy your trained "
        "weights file to backend/best.pt"
    )

if os.path.exists(CLASSIFICATION_MODEL_PATH):
    print(f"Loading classification model: {CLASSIFICATION_MODEL_PATH}")
    cls_model = YOLO(CLASSIFICATION_MODEL_PATH)
else:
    print(
        "Classification model file not found. Set "
        "DERMAVISION_CLASSIFICATION_MODEL_PATH or copy your trained weights file "
        "to backend/best_ham.pt"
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
    top_predictions: list[ClassificationPrediction] = Field(default_factory=list)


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
    if det_model is None:
        raise HTTPException(
            status_code=503,
            detail="Detection model not loaded. Upload best.pt and restart backend.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        results = det_model(image, verbose=False)
        detections: list[Detection] = []
        top_predictions: list[ClassificationPrediction] = []
        reasons: list[str] = []
        mode = "classification"
        global_uncertain = False
        uncertain = False

        stage_a_boxes: list[tuple[list[float], float]] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    conf = float(box.conf[0])
                    if conf < DETECTION_CONFIDENCE_THRESHOLD:
                        continue
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    stage_a_boxes.append((xyxy, conf))
            break

        # Stage A: lesion gate
        if stage_a_boxes:
            mode = "detection"
            width, height = image.size
            stage_a_boxes.sort(key=lambda item: item[1], reverse=True)

            for xyxy, det_conf in stage_a_boxes:
                x1, y1, x2, y2 = xyxy
                left = max(0, min(width - 1, int(x1)))
                top = max(0, min(height - 1, int(y1)))
                right = max(left + 1, min(width, int(x2)))
                bottom = max(top + 1, min(height, int(y2)))
                crop = image.crop((left, top, right, bottom))

                label = "lesion"
                final_conf = det_conf
                crop_predictions: list[ClassificationPrediction] = []
                if cls_model is not None:
                    cls_result = cls_model(crop, verbose=False)[0]
                    probs: Any = getattr(cls_result, "probs", None)
                    if probs is not None and probs.data is not None:
                        probs_list = probs.data.tolist()
                        indexed = list(enumerate(probs_list))
                        indexed.sort(key=lambda item: item[1], reverse=True)
                        crop_predictions = [
                            ClassificationPrediction(
                                label=str(cls_model.names[int(class_id)]),
                                confidence=float(confidence),
                            )
                            for class_id, confidence in indexed[:3]
                        ]

                        top_class, top1 = indexed[0]
                        top2 = indexed[1][1] if len(indexed) > 1 else 0.0
                        margin = float(top1 - top2)
                        label = str(cls_model.names[int(top_class)])
                        final_conf = float(top1)

                        if final_conf < CLASSIFICATION_CONFIDENCE_THRESHOLD:
                            uncertain = True
                            reasons.append("low_classification_confidence")
                        if margin < CLASSIFICATION_MARGIN_THRESHOLD:
                            uncertain = True
                            reasons.append("low_classification_margin")

                detections.append(
                    Detection(
                        label=label,
                        confidence=final_conf,
                        box=xyxy,
                        top_predictions=crop_predictions,
                    )
                )

            reasons = sorted(set(reasons))
            return AnalysisResponse(
                mode=mode,
                uncertain=uncertain,
                threshold=CLASSIFICATION_CONFIDENCE_THRESHOLD,
                global_uncertain=False,
                reasons=reasons,
                detections=detections,
                top_predictions=[],
            )

        # No lesion detected in Stage A -> abstain globally.
        global_uncertain = True
        reasons.append("no_lesion_detected")
        uncertain = True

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
