from __future__ import annotations

import io
import os
from typing import Any, Protocol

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
# "yolo" (default, backward-compatible): CLASSIFICATION_MODEL_PATH is a YOLO-cls
# checkpoint loaded via ultralytics.YOLO. "efficientnet": CLASSIFICATION_MODEL_PATH
# is a torch.save state_dict checkpoint produced by
# backend/colab/train_efficientnet_cls_colab.py (keys: model_state_dict, classes,
# backbone, imgsz).
CLASSIFICATION_BACKEND = os.getenv("DERMAVISION_CLASSIFICATION_BACKEND", "yolo").lower()
_default_classification_model_path = (
    "best_ham.pt" if CLASSIFICATION_BACKEND == "yolo" else "best_efficientnet_b3.pt"
)
CLASSIFICATION_MODEL_PATH = os.getenv(
    "DERMAVISION_CLASSIFICATION_MODEL_PATH", _default_classification_model_path
)
# Only used when DERMAVISION_CLASSIFICATION_BACKEND=ensemble. Weight order
# matches path order; default blend (B3=0.7, B5=0.3) is the best-performing
# sweep point measured in backend/colab/calibrate_ensemble_efficientnet_colab.py
# (see TODO.md) -- but that measurement used a B3 checkpoint that turned out to
# differ from the one actually deployed, so re-verify before trusting it blindly.
ENSEMBLE_MODEL_PATHS = [
    path.strip()
    for path in os.getenv(
        "DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS",
        "best_efficientnet_b3.pt,best_efficientnet_b5.pt",
    ).split(",")
    if path.strip()
]
ENSEMBLE_WEIGHTS = [
    float(weight.strip())
    for weight in os.getenv("DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS", "0.7,0.3").split(",")
    if weight.strip()
]


class ClassifierBackend(Protocol):
    def predict(self, crop: Image.Image) -> list[tuple[str, float]]:
        """Return (label, confidence) for every class, sorted by confidence desc."""
        ...


class YoloClassifierBackend:
    def __init__(self, model_path: str) -> None:
        self.model = YOLO(model_path)

    def predict(self, crop: Image.Image) -> list[tuple[str, float]]:
        result = self.model(crop, verbose=False)[0]
        probs: Any = getattr(result, "probs", None)
        if probs is None or probs.data is None:
            return []
        indexed = [
            (str(self.model.names[class_id]), float(confidence))
            for class_id, confidence in enumerate(probs.data.tolist())
        ]
        indexed.sort(key=lambda item: item[1], reverse=True)
        return indexed


class EfficientNetClassifierBackend:
    def __init__(self, model_path: str) -> None:
        import torch
        import timm
        from torchvision import transforms

        checkpoint = torch.load(model_path, map_location="cpu")
        self.classes: list[str] = checkpoint["classes"]
        backbone = checkpoint.get("backbone", "efficientnet_b3")
        imgsz = checkpoint.get("imgsz", 224)

        self.model = timm.create_model(
            backbone, pretrained=False, num_classes=len(self.classes)
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]
        self.transform = transforms.Compose(
            [
                transforms.Resize(int(imgsz * 1.14)),
                transforms.CenterCrop(imgsz),
                transforms.ToTensor(),
                transforms.Normalize(imagenet_mean, imagenet_std),
            ]
        )
        self._torch = torch

    def predict(self, crop: Image.Image) -> list[tuple[str, float]]:
        tensor = self.transform(crop.convert("RGB")).unsqueeze(0)
        with self._torch.no_grad():
            logits = self.model(tensor)
            probs = self._torch.softmax(logits, dim=1)[0].tolist()
        indexed = list(zip(self.classes, probs))
        indexed.sort(key=lambda item: item[1], reverse=True)
        return indexed


class EnsembleClassifierBackend:
    """Averages softmax probabilities across multiple EfficientNet checkpoints
    (e.g. B3 + B5). Weight order matches model_paths order. See TODO.md for
    the measured B3+B5 blend results.
    """

    def __init__(self, model_paths: list[str], weights: list[float]) -> None:
        if len(model_paths) != len(weights):
            raise ValueError("model_paths and weights must have the same length")
        self.backends = [EfficientNetClassifierBackend(path) for path in model_paths]
        self.weights = weights

    def predict(self, crop: Image.Image) -> list[tuple[str, float]]:
        combined: dict[str, float] = {}
        for backend, weight in zip(self.backends, self.weights):
            for label, confidence in backend.predict(crop):
                combined[label] = combined.get(label, 0.0) + weight * confidence
        indexed = sorted(combined.items(), key=lambda item: item[1], reverse=True)
        return indexed


det_model: YOLO | None = None
cls_backend: ClassifierBackend | None = None

if os.path.exists(DETECTION_MODEL_PATH):
    print(f"Loading detection model: {DETECTION_MODEL_PATH}")
    det_model = YOLO(DETECTION_MODEL_PATH)
else:
    print(
        "Detection model file not found. Set DERMAVISION_DETECTION_MODEL_PATH or copy your trained "
        "weights file to backend/best.pt"
    )

if CLASSIFICATION_BACKEND == "ensemble":
    missing_ensemble_paths = [path for path in ENSEMBLE_MODEL_PATHS if not os.path.exists(path)]
    if missing_ensemble_paths:
        print(
            f"Ensemble classification models not found: {missing_ensemble_paths}. Set "
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS or copy the weights files into backend/."
        )
    else:
        print(f"Loading ensemble classification models: {ENSEMBLE_MODEL_PATHS} (weights {ENSEMBLE_WEIGHTS})")
        cls_backend = EnsembleClassifierBackend(ENSEMBLE_MODEL_PATHS, ENSEMBLE_WEIGHTS)
elif os.path.exists(CLASSIFICATION_MODEL_PATH):
    print(
        f"Loading classification model ({CLASSIFICATION_BACKEND}): {CLASSIFICATION_MODEL_PATH}"
    )
    cls_backend = (
        EfficientNetClassifierBackend(CLASSIFICATION_MODEL_PATH)
        if CLASSIFICATION_BACKEND == "efficientnet"
        else YoloClassifierBackend(CLASSIFICATION_MODEL_PATH)
    )
else:
    print(
        "Classification model file not found. Set "
        "DERMAVISION_CLASSIFICATION_MODEL_PATH or copy your trained weights file "
        f"to backend/{_default_classification_model_path}"
    )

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
                if cls_backend is not None:
                    indexed = cls_backend.predict(crop)
                    if indexed:
                        crop_predictions = [
                            ClassificationPrediction(label=class_label, confidence=confidence)
                            for class_label, confidence in indexed[:3]
                        ]

                        top_label, top1 = indexed[0]
                        top2 = indexed[1][1] if len(indexed) > 1 else 0.0
                        margin = float(top1 - top2)
                        label = top_label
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

