"""
Stage A detection training script for DermaVision (YOLOv8, Colab-ready) --
vascular_lesion fix.

New file, NOT an edit of train_stage_a_detect_colab.py (see TODO.md, "Od tego
zaczynamy: Stage A nie wykrywa vascular_lesion"), so that script's already-
measured results stay reproducible/comparable.

Problem this fixes: Stage A (the lesion detector) is trained only on ISIC 2018
Task 1 segmentation masks, where vascular_lesion is rare-to-absent. The
detector frequently draws no box at all on vascular_lesion photos, so those
images never reach Stage B regardless of classifier quality.

Fix: in addition to the ISIC 2018 + PH2-negatives pipeline from the original
script, pull vascular_lesion images from HAM10000 + ISIC 2019 (same sources
Stage B already uses) and add them with a weak/heuristic centered bounding box
(~85% of the frame) instead of a real segmentation mask -- justified by these
being dermoscopic photos already framed on the lesion. Added to the **train
split only**, never val/test, so the detection validation metric stays on
real segmentation-derived ground truth.

Base checkpoint is YOLO26n (`yolo26n.pt`), not YOLOv8n like the current
production detector -- an explicit user choice, made knowingly on top of the
data change rather than as an isolated architecture experiment. This means a
"did the fix work" comparison against production best.pt mixes two variables
(new data + newer architecture), not just one.

Requirements in Colab: NONE beyond a GPU runtime -- this script installs its
own Python packages and expects /root/.kaggle/kaggle.json (or
KAGGLE_USERNAME/KAGGLE_KEY env vars) for the Kaggle downloads. Paste the whole
file into a single Colab cell and run it.
"""

from __future__ import annotations

import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics", "pyyaml", "pandas", "kaggle", "pillow", "numpy"],
    check=True,
)

import glob
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


DATASET_ROOT = Path("/content/derma_det_vasc")
IMAGES = DATASET_ROOT / "images"
LABELS = DATASET_ROOT / "labels"
SPLITS = ("train", "val", "test")

RAW_ROOT = Path("/content/raw_derma_vasc")
ISIC_ROOT = RAW_ROOT / "isic2018"
PH2_ROOT = RAW_ROOT / "ph2"
HAM_ROOT = RAW_ROOT / "ham10000"
ISIC2019_ROOT = RAW_ROOT / "isic2019"
HEALTHY_NEG_ROOT = Path("/content/healthy_negatives")

KAGGLE_ISIC2018 = "tschandl/isic2018-challenge-task1-data-segmentation"
KAGGLE_PH2 = "spacesurfer/ph2-dataset"
KAGGLE_HAM10000 = "kmader/skin-cancer-mnist-ham10000"
KAGGLE_ISIC2019 = "andrewmvd/isic-2019"

RANDOM_SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.10

# Fraction of the frame the weak vascular_lesion box covers, centered.
# Dermoscopic photos are shot framed on the lesion, so a large centered box
# is a reasonable stand-in for a real segmentation mask -- not accurate at
# the pixel level, but good enough to teach the detector "something is here"
# for a visual pattern (diffuse redness, no sharp pigmented border) it
# currently never learns at all.
WEAK_BOX_FRAC = 0.85
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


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
        run(f"kaggle datasets download -d {KAGGLE_ISIC2018} -p {ISIC_ROOT} --unzip")

    ph2_marker = list(PH2_ROOT.rglob("PH2Dataset"))
    if not ph2_marker:
        PH2_ROOT.mkdir(parents=True, exist_ok=True)
        run(f"kaggle datasets download -d {KAGGLE_PH2} -p {PH2_ROOT} --unzip")

    ham_marker = list(HAM_ROOT.rglob("HAM10000_metadata.csv"))
    if not ham_marker:
        HAM_ROOT.mkdir(parents=True, exist_ok=True)
        run(f"kaggle datasets download -d {KAGGLE_HAM10000} -p {HAM_ROOT} --unzip")

    isic2019_marker = list(ISIC2019_ROOT.rglob("*GroundTruth*.csv"))
    if not isic2019_marker:
        ISIC2019_ROOT.mkdir(parents=True, exist_ok=True)
        run(f"kaggle datasets download -d {KAGGLE_ISIC2019} -p {ISIC2019_ROOT} --unzip")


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
    dst_name: str | None = None,
) -> None:
    name = dst_name or src_img.name
    dst_img = IMAGES / split / name
    dst_lbl = LABELS / split / f"{Path(name).stem}.txt"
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


def image_index(root: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            indexed.setdefault(path.stem, path)
    return indexed


def collect_ham10000_vascular(root: Path) -> list[Path]:
    import pandas as pd

    metadata_matches = list(root.rglob("HAM10000_metadata.csv")) or list(
        root.rglob("ham10000_metadata.csv")
    )
    if not metadata_matches:
        return []

    images = image_index(root)
    df = pd.read_csv(metadata_matches[0])

    paths: list[Path] = []
    for row in df.itertuples(index=False):
        dx = str(getattr(row, "dx", "")).strip().lower()
        if dx != "vasc":
            continue
        image_id = str(getattr(row, "image_id", "")).strip()
        path = images.get(image_id)
        if path:
            paths.append(path)
    return paths


def collect_isic2019_vascular(root: Path) -> list[Path]:
    import pandas as pd

    candidates = sorted(root.rglob("*GroundTruth*.csv")) + sorted(root.rglob("*groundtruth*.csv"))
    if not candidates:
        return []

    images = image_index(root)
    df = pd.read_csv(candidates[0])

    image_column = None
    for candidate in ("image", "image_id", "Image", "ID"):
        if candidate in df.columns:
            image_column = candidate
            break
    if image_column is None or "VASC" not in df.columns:
        return []

    # Diagnosis columns are one-hot/soft-labeled; a row counts as vascular
    # only when VASC is strictly the top-scoring column (consistent with how
    # train_efficientnet_cls_colab.py picks a single label per row).
    label_columns = [c for c in ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC") if c in df.columns]

    paths: list[Path] = []
    for row in df.itertuples(index=False):
        scores = [(c, float(getattr(row, c))) for c in label_columns]
        if not scores:
            continue
        best_column, best_score = max(scores, key=lambda item: item[1])
        if best_column != "VASC" or best_score <= 0:
            continue
        image_id = str(getattr(row, image_column)).strip()
        path = images.get(image_id)
        if path:
            paths.append(path)
    return paths


def add_vascular_lesions() -> int:
    """Add weak-labeled vascular_lesion images to the TRAIN split only."""
    ham_paths = collect_ham10000_vascular(HAM_ROOT)
    isic19_paths = collect_isic2019_vascular(ISIC2019_ROOT)
    print(f"vascular_lesion candidates: HAM10000={len(ham_paths)}, ISIC2019={len(isic19_paths)}")

    # De-dupe by filename stem; prefer ISIC 2019 on collision (same priority
    # order used in train_efficientnet_cls_colab.py).
    by_stem: dict[str, tuple[str, Path]] = {}
    for path in ham_paths:
        by_stem[path.stem] = ("ham10000", path)
    for path in isic19_paths:
        by_stem[path.stem] = ("isic2019", path)

    weak_box = (0.5, 0.5, WEAK_BOX_FRAC, WEAK_BOX_FRAC)
    added = 0
    skipped_corrupt = 0
    for source, path in by_stem.values():
        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError):
            skipped_corrupt += 1
            continue

        # Prefixed to avoid filename collisions with ISIC 2018 train images,
        # and to make it obvious in the dataset which images carry a weak
        # (non-mask-derived) label.
        dst_name = f"vasc_{source}_{path.name}"
        copy_with_label(path, "train", weak_box, dst_name=dst_name)
        added += 1

    print(f"vascular_lesion added to train: {added} (skipped corrupt: {skipped_corrupt})")
    return added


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
    # Train-split only, by construction (add_vascular_lesions never touches
    # val/test) -- keeps the detection validation metric on real
    # segmentation-derived ground truth only.
    n_vasc = add_vascular_lesions()
    n_neg = add_healthy_negatives()
    ensure_min_test_split()
    print(f"Prepared dataset: ISIC2018={n_isic}, vascular_lesion(train-only)={n_vasc}, healthy_neg={n_neg}")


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

model = YOLO("yolo26n.pt")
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
    name="stage_a_detect_vasc",
    exist_ok=True,
)

best_path = "/content/runs_derma/stage_a_detect_vasc/weights/best.pt"
print("BEST:", best_path)

# Ultralytics always names the checkpoint best.pt, same as the original
# (non-vascular-fix) Stage A script -- only the run directory differs. Copy
# under a distinct name so downloading this next to the production best.pt
# (backend/best.pt) can't silently overwrite it before it's been compared.
export_path = "/content/export/best_vasc.pt"
Path(export_path).parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(best_path, export_path)
print("EXPORT (rename-safe copy):", export_path)

best_model = YOLO(best_path)
metrics = best_model.val(data=str(yaml_path), split="val", conf=0.25)
print(metrics)

best_model.predict(
    source=str(IMAGES / "test"),
    conf=0.25,
    save=True,
    project="/content/runs_derma",
    name="stage_a_vasc_pred",
    exist_ok=True,
)
print("Predictions saved in /content/runs_derma/stage_a_vasc_pred")
