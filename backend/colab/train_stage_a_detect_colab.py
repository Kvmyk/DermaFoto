"""
Stage A detection training script for DermaVision (YOLOv8, Colab-ready).

Hardcoded sources (Kaggle):
- ISIC 2018 Task 1 segmentation (only source of boxes; masks are converted to boxes)

PH2 used to be downloaded here as a "supplement" but was never read by any step of this
script, so the download was removed on 2026-09-22: its licence allows research and teaching
only and forbids redistribution, and there is no reason to pull a licensed dataset that
nothing uses.

Requirements in Colab:
- /root/.kaggle/kaggle.json
"""

from __future__ import annotations

import glob
import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO


DATASET_ROOT = Path("/content/derma_det")
IMAGES = DATASET_ROOT / "images"
LABELS = DATASET_ROOT / "labels"
SPLITS = ("train", "val", "test")

RAW_ROOT = Path("/content/raw_derma")
ISIC_ROOT = RAW_ROOT / "isic2018"
HEALTHY_NEG_ROOT = Path("/content/healthy_negatives")

KAGGLE_ISIC = "tschandl/isic2018-challenge-task1-data-segmentation"

RANDOM_SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.10


def run(cmd: str) -> None:
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def ensure_kaggle_token() -> None:
    username = os.getenv("KAGGLE_USERNAME", "").strip()
    key = os.getenv("KAGGLE_KEY", "").strip()
    token_path = Path("/root/.kaggle/kaggle.json")
    if username and key:
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(
            json.dumps({"username": username, "key": key}),
            encoding="utf-8",
        )
        run("chmod 600 /root/.kaggle/kaggle.json")
        return

    if not token_path.exists():
        raise FileNotFoundError(
            "Missing Kaggle credentials.\n"
            "Provide either env vars KAGGLE_USERNAME/KAGGLE_KEY or file "
            "/root/.kaggle/kaggle.json.\n"
            "In Colab run:\n"
            "  import os\n"
            "  os.environ['KAGGLE_USERNAME'] = 'your_kaggle_username'\n"
            "  os.environ['KAGGLE_KEY'] = 'your_kaggle_key'\n"
            "OR:\n"
            "  !mkdir -p /root/.kaggle\n"
            "  !cp /content/kaggle.json /root/.kaggle/kaggle.json\n"
            "  !chmod 600 /root/.kaggle/kaggle.json"
        )


def ensure_raw_datasets() -> None:
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_kaggle_token()
    run("pip install -q kaggle")

    isic_marker = list(ISIC_ROOT.rglob("*Training_Input*"))
    if not isic_marker:
        ISIC_ROOT.mkdir(parents=True, exist_ok=True)
        run(f"kaggle datasets download -d {KAGGLE_ISIC} -p {ISIC_ROOT} --unzip")


def ensure_dataset_layout() -> None:
    for split in SPLITS:
        (IMAGES / split).mkdir(parents=True, exist_ok=True)
        (LABELS / split).mkdir(parents=True, exist_ok=True)


def bbox_from_mask(mask_path: Path) -> tuple[float, float, float, float] | None:
    arr = np.array(Image.open(mask_path).convert("L"))
    ys, xs = np.where(arr > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    h, w = arr.shape

    x_center = ((x_min + x_max) / 2.0) / w
    y_center = ((y_min + y_max) / 2.0) / h
    bw = (x_max - x_min + 1) / w
    bh = (y_max - y_min + 1) / h
    return x_center, y_center, bw, bh


def copy_with_label(
    src_img: Path,
    split: str,
    yolo_box: tuple[float, float, float, float] | None,
) -> None:
    dst_img = IMAGES / split / src_img.name
    dst_lbl = LABELS / split / f"{src_img.stem}.txt"
    shutil.copy2(src_img, dst_img)

    if yolo_box is None:
        dst_lbl.write_text("", encoding="utf-8")
    else:
        x_center, y_center, bw, bh = yolo_box
        dst_lbl.write_text(
            f"0 {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}\n",
            encoding="utf-8",
        )


def assign_split(idx: int, n: int) -> str:
    val_cut = int(n * VAL_RATIO)
    test_cut = int(n * TEST_RATIO)
    if idx < val_cut:
        return "val"
    if idx < val_cut + test_cut:
        return "test"
    return "train"


def build_from_isic() -> int:
    input_dirs = sorted(ISIC_ROOT.rglob("*Training_Input*")) + sorted(
        ISIC_ROOT.rglob("*Validation_Input*")
    )
    mask_dirs = sorted(ISIC_ROOT.rglob("*Training_GroundTruth*")) + sorted(
        ISIC_ROOT.rglob("*Validation_GroundTruth*")
    )
    if not input_dirs or not mask_dirs:
        raise FileNotFoundError("Cannot locate ISIC input/mask folders.")

    images: list[Path] = []
    for d in input_dirs:
        images.extend(sorted(d.glob("*.jpg")))

    mask_index: dict[str, Path] = {}
    for d in mask_dirs:
        for p in d.glob("*.png"):
            mask_index[p.stem] = p

    random.seed(RANDOM_SEED)
    random.shuffle(images)

    used = 0
    for i, img in enumerate(images):
        split = assign_split(i, len(images))
        mask = mask_index.get(f"{img.stem}_segmentation") or mask_index.get(img.stem)
        if mask is None:
            continue
        box = bbox_from_mask(mask)
        if box is None:
            continue
        copy_with_label(img, split, box)
        used += 1
    return used


def add_healthy_negatives(limit: int = 300) -> int:
    if not HEALTHY_NEG_ROOT.exists():
        return 0
    files: list[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files.extend(sorted(HEALTHY_NEG_ROOT.glob(ext)))

    random.seed(RANDOM_SEED + 2)
    random.shuffle(files)
    files = files[:limit]

    for i, img in enumerate(files):
        split = "val" if i % 10 == 0 else "train"
        copy_with_label(img, split, None)
    return len(files)


def ensure_min_test_split() -> None:
    if any((IMAGES / "test").glob("*")):
        return
    train_imgs = sorted((IMAGES / "train").glob("*"))
    move_n = max(1, len(train_imgs) // 20)
    for p in train_imgs[:move_n]:
        (IMAGES / "test" / p.name).write_bytes(p.read_bytes())
        p.unlink()
        src_lbl = LABELS / "train" / f"{p.stem}.txt"
        dst_lbl = LABELS / "test" / f"{p.stem}.txt"
        dst_lbl.write_text(src_lbl.read_text(encoding="utf-8"), encoding="utf-8")
        src_lbl.unlink()


def bootstrap_dataset() -> None:
    if (IMAGES / "train").exists() and any((IMAGES / "train").glob("*")):
        print(f"Dataset already present: {DATASET_ROOT}")
        return

    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    ensure_dataset_layout()
    ensure_raw_datasets()

    n_isic = build_from_isic()
    n_neg = add_healthy_negatives()
    ensure_min_test_split()
    print(f"Prepared dataset: ISIC={n_isic}, healthy_neg={n_neg}")


def ensure_empty_label_for_unlabeled_images(split: str) -> tuple[int, int]:
    img_files: list[str] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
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


bootstrap_dataset()

for split in SPLITS:
    if not (IMAGES / split).exists():
        raise FileNotFoundError(f"Missing directory: {IMAGES / split}")
    if not (LABELS / split).exists():
        raise FileNotFoundError(f"Missing directory: {LABELS / split}")

for split in SPLITS:
    n_imgs, n_created = ensure_empty_label_for_unlabeled_images(split)
    print(f"[{split}] images={n_imgs}, created_empty_labels={n_created}")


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

best_path = "/content/runs_derma/stage_a_detect/weights/best.pt"
print("BEST:", best_path)

best_model = YOLO(best_path)
metrics = best_model.val(data=str(yaml_path), split="val", conf=0.25)
print(metrics)

best_model.predict(
    source=str(IMAGES / "test"),
    conf=0.25,
    save=True,
    project="/content/runs_derma",
    name="stage_a_pred",
    exist_ok=True,
)
print("Predictions saved in /content/runs_derma/stage_a_pred")
