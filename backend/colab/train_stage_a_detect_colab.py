"""
Stage A detection training script for DermaVision (YOLOv8, Colab-ready).

How to use:
1) Prepare YOLO-format dataset at /content/derma_det:
   - images/train, images/val, images/test
   - labels/train, labels/val, labels/test
2) Healthy-negative images are supported; missing label files will be auto-created as empty .txt.
3) Run this script in Colab (GPU runtime recommended).
"""

from __future__ import annotations

import glob
from pathlib import Path

import yaml
from ultralytics import YOLO


# === 1) Paths (adjust if needed) ===
DATASET_ROOT = Path("/content/derma_det")
IMAGES = DATASET_ROOT / "images"
LABELS = DATASET_ROOT / "labels"
SPLITS = ("train", "val", "test")


# === 2) Validate structure + ensure empty labels for negatives ===
def ensure_empty_label_for_unlabeled_images(split: str) -> tuple[int, int]:
    img_files: list[str] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        img_files.extend(glob.glob(str(IMAGES / split / ext)))

    created = 0
    for img in img_files:
        stem = Path(img).stem
        txt = LABELS / split / f"{stem}.txt"
        if not txt.exists():
            txt.parent.mkdir(parents=True, exist_ok=True)
            txt.write_text("", encoding="utf-8")
            created += 1

    return len(img_files), created


for split in SPLITS:
    if not (IMAGES / split).exists():
        raise FileNotFoundError(f"Missing directory: {IMAGES / split}")
    if not (LABELS / split).exists():
        raise FileNotFoundError(f"Missing directory: {LABELS / split}")

for split in SPLITS:
    n_imgs, n_created = ensure_empty_label_for_unlabeled_images(split)
    print(f"[{split}] images={n_imgs}, created_empty_labels={n_created}")


# === 3) Write data.yaml ===
data_yaml = {
    "path": str(DATASET_ROOT),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {0: "lesion"},
}

yaml_path = DATASET_ROOT / "data.yaml"
with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

print("Saved:", yaml_path)


# === 4) Train YOLOv8 detect ===
model = YOLO("yolov8n.pt")

model.train(
    data=str(yaml_path),
    task="detect",
    epochs=80,
    imgsz=640,
    batch=16,
    device=0,
    workers=2,
    cache=True,
    optimizer="AdamW",
    lr0=1e-3,
    weight_decay=5e-4,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,
    translate=0.08,
    scale=0.2,
    shear=2.0,
    fliplr=0.5,
    mosaic=0.5,
    mixup=0.1,
    close_mosaic=10,
    patience=20,
    project="/content/runs_derma",
    name="stage_a_detect",
    exist_ok=True,
)


# === 5) Evaluate best checkpoint ===
best_path = "/content/runs_derma/stage_a_detect/weights/best.pt"
print("BEST:", best_path)

best_model = YOLO(best_path)
metrics = best_model.val(data=str(yaml_path), split="val", conf=0.25)
print(metrics)


# === 6) Quick prediction preview ===
best_model.predict(
    source=str(IMAGES / "test"),
    conf=0.25,
    save=True,
    project="/content/runs_derma",
    name="stage_a_pred",
    exist_ok=True,
)
print("Predictions saved in /content/runs_derma/stage_a_pred")
