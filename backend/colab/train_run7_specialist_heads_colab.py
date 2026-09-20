"""Run 7 of the Stage B classifier: the second model of the pair stops being another
generalist and becomes a specialist on the two boundaries where all the errors are.

Why (measured on the run 6 predictions, primary test, pair ConvNeXt-Small + B3):
 - 655 photos are predicted as actinic keratosis / seborrheic-type keratosis / BCC, and
   134 of them are wrong INSIDE that triangle: 11.0 pp of accuracy in one decision;
 - 58 more errors are nevus vs melanoma: another 4.8 pp;
 - in 71% of the triangle errors the true class is ranked second, but the median margin of
   the wrong class over the true one is 0.501, so the generalist is confidently wrong.
   A head on frozen features cannot fix that: the representation itself lacks the cues,
   which is why the specialist is trained end to end, and for the keratinocyte triangle at
   a genuinely higher resolution (HAM10000 and ISIC 2019 originals are 600x450 and larger,
   while runs 4-6 stored everything at 448).

Architecture (unchanged constraint: at most two networks at inference):
 model 1: ConvNeXt-Small from run 6 (`best_cn42_run6.pt`), reused as is, 7 classes;
 model 2: EfficientNet-B3 trained here with three heads on one backbone:
   - 7 classes, so the pair behaves exactly as today and B3 keeps its melanoma vote,
   - 3 classes (actinic keratoses / benign keratosis / BCC), trained only on those photos,
     at 448 px from a 640 px rebuild of the dataset,
   - 2 classes (nevus / melanoma), trained only on those photos.

Inference: the pair averages its 7-class probabilities as today; if the argmax falls in the
keratinocyte triangle, the decision inside the triangle is blended with the 3-class head; if
it falls on nevus or melanoma, it is blended with the 2-class head. The blend keeps the total
probability mass of the group, so routing never changes, only the choice within the group.

Safety by construction: the keratinocyte head only ever touches photos the pair already
called a keratinocyte lesion, so it cannot change a single melanoma decision. The melanocytic
head can, so its blending weight is chosen on the clean validation set under a hard constraint
that melanoma recall must not drop below the base pair.

Nothing is fitted on the test set, and every knob (TTA, the two blending weights, the optional
class-prior correction) is accepted only if it gains at least --min-val-gain on the clean
validation set, otherwise it stays at zero. The floor is therefore today's pair: if the
specialist heads do not help, the reported system is the unchanged ConvNeXt-Small + B3.

Data: identical split to runs 4-6 (same val/test photos, asserted), plus a second copy of the
dataset written at 640 px, holding the triangle classes for training and all classes for
val/test, because the 3-class head is evaluated on whatever the pair routes to it.

Expected on the primary test, starting from 76.9%: keratinocyte head +1.0 to 2.5 pp,
melanocytic head +0.5 to 1.5 pp plus melanoma recall, TTA and prior correction +0.3 to 1.0 pp,
so 79 to 80.5% with roughly even odds of clearing 80%.

Expected time on A100: 640 px rebuild ~10 min, B3 multi-task ~35-45 min, tuning and evaluation
~25 min, so about 1 h 15 min. ConvNeXt-Small is not retrained.

Usage on Colab (upload kaggle.json first, paste this file into a cell, run it, then):

    sys.argv = ["train_run7_specialist_heads_colab.py"]
    main()

If the manifest is not found automatically, pass its folder, e.g.:

    sys.argv = ["train_run7_specialist_heads_colab.py",
                "--manifest-dir", "/content/dermavision_lesion_grouped/manifest"]

Tested locally on synthetic data (tiny images, 2 epochs): the multi-task loop with three
mixed-resolution losses, the SWA average, the routing and blending, the val-constrained
tuning and the full report run end to end.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


HAM10000_SLUG = "kmader/skin-cancer-mnist-ham10000"
ISIC_2019_SLUG = "andrewmvd/isic-2019"
PAD_UFES_SLUG = "mahdavi1202/skin-cancer"

APP_CLASSES = (
    "actinic_keratoses",
    "basal_cell_carcinoma",
    "benign_keratosis_like",
    "dermatofibroma",
    "melanocytic_nevus",
    "melanoma",
    "vascular_lesion",
)
CLASSES = sorted(APP_CLASSES)  # ImageFolder / checkpoint class order

HAM_DX_MAP = {
    "akiec": "actinic_keratoses",
    "bcc": "basal_cell_carcinoma",
    "bkl": "benign_keratosis_like",
    "df": "dermatofibroma",
    "nv": "melanocytic_nevus",
    "mel": "melanoma",
    "vasc": "vascular_lesion",
}

ISIC_COLUMN_MAP = {
    "AK": "actinic_keratoses",
    "AKIEC": "actinic_keratoses",
    "BCC": "basal_cell_carcinoma",
    "BKL": "benign_keratosis_like",
    "DF": "dermatofibroma",
    "NV": "melanocytic_nevus",
    "MEL": "melanoma",
    "VASC": "vascular_lesion",
}

PAD_UFES_DIAGNOSTIC_MAP = {
    "ACK": "actinic_keratoses",
    "BCC": "basal_cell_carcinoma",
    "SEK": "benign_keratosis_like",
    "NEV": "melanocytic_nevus",
    "MEL": "melanoma",
}

FOLDER_NAME_MAP = {
    "actinic_keratoses": "actinic_keratoses",
    "ak": "actinic_keratoses",
    "akiec": "actinic_keratoses",
    "basal_cell_carcinoma": "basal_cell_carcinoma",
    "bcc": "basal_cell_carcinoma",
    "benign_keratosis_like": "benign_keratosis_like",
    "bkl": "benign_keratosis_like",
    "dermatofibroma": "dermatofibroma",
    "df": "dermatofibroma",
    "melanocytic_nevus": "melanocytic_nevus",
    "nevus": "melanocytic_nevus",
    "nv": "melanocytic_nevus",
    "melanoma": "melanoma",
    "mel": "melanoma",
    "vascular_lesion": "vascular_lesion",
    "vasc": "vascular_lesion",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Run 7: one generalist reused from run 6 plus one multi-task specialist trained here.
PRETRAINED_TAG = {
    "convnext_small": "convnext_small.in12k_ft_in1k",
    "efficientnet_b3": "efficientnet_b3",
}
SPECIALIST = {"key": "b3mt", "backbone": "efficientnet_b3", "seed": 42}
GENERALIST = {"key": "cn42", "backbone": "convnext_small", "run6_file": "best_cn42_run6.pt"}
# Runs 3-6 used these; kept only so their checkpoints can be loaded for comparison.
LEGACY_BACKBONES = ("efficientnet_b3", "convnext_tiny")
SHORT_NAME = {
    "convnext_small": "convnext_s",
    "efficientnet_b3": "b3",
    "convnext_tiny": "convnext",
}
CHECKPOINT_VARIANTS = ("best", "last", "swa")

# The two decisions that hold 15.8 pp of accuracy (measured on run 6, primary test).
TRIANGLE = ("actinic_keratoses", "benign_keratosis_like", "basal_cell_carcinoma")
MELANOCYTIC = ("melanocytic_nevus", "melanoma")
# name -> (classes, which dataset it is served from, input size key)
SUBTASKS = {
    "tri": {"classes": TRIANGLE, "dataset": "highres", "imgsz_arg": "tri_imgsz",
            "label": "keratinocyte triangle"},
    "mel": {"classes": MELANOCYTIC, "dataset": "main", "imgsz_arg": "imgsz",
            "label": "nevus vs melanoma"},
}

RECIPES = {
    # Unchanged from run 5, so the seeds and the averaging are the only differences.
    "convnext_small": {
        "lr": 2e-4, "batch": 32, "dropout": 0.2, "drop_path": 0.3,
        "epochs": 28, "warmup_epochs": 3, "patience": 9, "layer_decay": 0.92,
    },
    "efficientnet_b3": {
        "lr": 2e-4, "batch": 32, "dropout": 0.3, "drop_path": 0.2,
        "epochs": 25, "warmup_epochs": 1, "patience": 8, "layer_decay": None,
    },
}
SHARED_RECIPE = {
    "samples_per_epoch": 14000,
    "class_balance_power": 1.0,
    "weight_decay": 0.05,
    "label_smoothing": 0.0,
    "ema_decay": 0.998,
}

# Run 1/2 split: val/test selections must be reproduced exactly.
RUN1_SPLIT = {"seed": 42, "max_val": 300, "max_test": 300, "train_cap": 3000}

# Frontend risk tiers (frontend/lib/lesion-classes.ts).
BINARY_TASKS = {
    "malignant": ("melanoma", "basal_cell_carcinoma"),
    "needs_consultation": ("melanoma", "basal_cell_carcinoma", "actinic_keratoses"),
    "melanoma": ("melanoma",),
}

SMARTPHONE_PREFIX = "PAT_"


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    source: str
    key: str
    lesion_id: str = field(default="", compare=False)
    patient_id: str = field(default="", compare=False)


DRIVE_ROOT = "/content/drive/MyDrive/dermavision_lesion_grouped"
MANIFEST_FILES = ("isic_archive_new_images.csv.gz", "isic_archive_current_images.csv.gz")
MANIFEST_URL_BASE = "https://raw.githubusercontent.com/Kvmyk/DermaFoto/main/backend/colab/data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 7: ConvNeXt-Small from run 6 plus a multi-task B3 specialist on the two hard boundaries."
    )
    parser.add_argument("--workdir", default="/content/dermavision_lesion_grouped")
    parser.add_argument("--data-dir", default=None, help="Default: <workdir>/lesion_grouped_v4_cls (run 4 dataset)")
    parser.add_argument("--highres-dir", default=None,
                        help="Default: <workdir>/lesion_grouped_v7_hi (triangle train + all val/test at --hi-resize-to)")
    parser.add_argument("--raw-dir", default=None, help="Default: <workdir>/raw (shared with runs 1-4)")
    parser.add_argument("--drive-root", default=DRIVE_ROOT)
    parser.add_argument("--export-dir", default=None, help="Default: <drive-root>/export_v7")
    parser.add_argument("--run6-dir", default=None, help="Default: <drive-root>/export_v6 (best_*_run6.pt)")
    parser.add_argument("--run5-dir", default=None, help="Default: <drive-root>/export_v5 (best_*_run5.pt)")
    parser.add_argument("--run4-dir", default=None, help="Default: <drive-root>/export_v4 (best_*_isic_archive_v4.pt)")
    parser.add_argument("--run3-dir", default=None, help="Default: <drive-root>/export_v3 (best_*_highres_v3.pt)")
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--manifest-url-base", default=MANIFEST_URL_BASE)
    parser.add_argument("--archive-tar", default=None, help="Default: <drive-root>/isic_archive_448.tar")
    parser.add_argument("--download-threads", type=int, default=32)
    parser.add_argument("--no-drive", action="store_true", help="Do not mount Google Drive (local tests).")
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--resize-to", type=int, default=448, help="Longest side of stored images.")
    parser.add_argument("--hi-resize-to", type=int, default=640,
                        help="Longest side of the rebuilt images used by the keratinocyte head.")
    parser.add_argument("--tri-imgsz", type=int, default=448, help="Input size of the keratinocyte head.")
    parser.add_argument("--epochs-b3", type=int, default=RECIPES["efficientnet_b3"]["epochs"])
    parser.add_argument("--batch", type=int, default=32, help="Kept at 32 on every GPU so the recipe equals runs 3-6.")
    parser.add_argument("--subtask-batch", type=int, default=24, help="Batch size of each specialist head.")
    parser.add_argument("--samples-per-epoch", type=int, default=SHARED_RECIPE["samples_per_epoch"])
    parser.add_argument("--lambda-tri", type=float, default=0.5, help="Weight of the keratinocyte loss.")
    parser.add_argument("--lambda-mel", type=float, default=0.5, help="Weight of the melanocytic loss.")
    parser.add_argument("--subtask-every", type=int, default=1,
                        help="Run the specialist losses every N optimisation steps (2 halves their cost).")
    parser.add_argument("--swa-start-fraction", type=float, default=0.6,
                        help="Averaging of the EMA weights starts after this fraction of the schedule.")
    parser.add_argument("--bn-recalibration-batches", type=int, default=100,
                        help="Training batches used to recompute BatchNorm statistics of an averaged model.")
    parser.add_argument("--blend-step", type=float, default=0.1, help="Grid step of the blending weights on clean val.")
    parser.add_argument("--min-val-gain", type=float, default=0.003,
                        help="A knob is accepted only if it gains at least this much accuracy on clean val.")
    parser.add_argument("--max-bal-drop", type=float, default=0.01,
                        help="How much balanced accuracy a knob may cost on clean val.")
    parser.add_argument("--prior-taus", default="0,0.25,0.5,0.75,1.0",
                        help="Grid for the class-prior correction; 0 disables it.")
    parser.add_argument("--no-tta", action="store_true", help="Do not even try horizontal-flip TTA.")
    parser.add_argument("--retrain", action="store_true", help="Train even if a finished checkpoint exists.")
    parser.add_argument("--dup-false-match-rate", type=float, default=0.002)
    parser.add_argument("--dup-calibration-sample", type=int, default=3000)
    parser.add_argument("--dup-min-sensitivity", type=float, default=0.9)
    parser.add_argument("--target-sensitivities", default="0.90,0.95,0.98")
    parser.add_argument("--prevalences", default="0.01,0.05")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.65)
    parser.add_argument("--margin-threshold", type=float, default=0.1)
    parser.add_argument("--min-tpr", type=float, default=0.8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 2))
    parser.add_argument("--cpu-threads", type=int, default=2, help="Threads for the CPU latency benchmark.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true", help="Skip Kaggle downloads (raw data already present).")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime arguments: {' '.join(unknown)}")
    return args


def recipe_for(spec: dict, args: argparse.Namespace) -> dict:
    backbone = spec["backbone"]
    return {**SHARED_RECIPE, **RECIPES[backbone], "imgsz": args.imgsz, "batch": args.batch,
            "samples_per_epoch": args.samples_per_epoch, "pretrained_tag": PRETRAINED_TAG.get(backbone, backbone),
            "seed": spec["seed"], "epochs": args.epochs_b3, "tri_imgsz": args.tri_imgsz,
            "subtask_batch": args.subtask_batch, "lambda_tri": args.lambda_tri, "lambda_mel": args.lambda_mel,
            "subtask_every": args.subtask_every, "hi_resize_to": args.hi_resize_to}


def class_indices(names) -> list[int]:
    return [CLASSES.index(c) for c in names]


def variant_path(export_dir: Path, key: str, variant: str) -> Path:
    """Checkpoint file of one model variant: best epoch, last epoch, SWA average or FixRes."""
    suffix = "" if variant == "best" else f"_{variant}"
    return export_dir / f"best_{key}_run7{suffix}.pt"


# --------------------------------------------------------------------------
# Setup and downloads (same sources as the training scripts)
# --------------------------------------------------------------------------


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_python_packages(no_install: bool) -> None:
    if no_install:
        return
    packages = [
        "timm", "scikit-learn", "scipy", "pillow", "torch", "torchvision",
        "kaggle", "pandas", "tqdm", "numpy", "psutil",
    ]
    run([sys.executable, "-m", "pip", "install", "-q", *packages])


def ensure_kaggle_token() -> None:
    username = os.getenv("KAGGLE_USERNAME", "").strip()
    key = os.getenv("KAGGLE_KEY", "").strip()
    token_path = Path.home() / ".kaggle" / "kaggle.json"
    if username and key:
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(json.dumps({"username": username, "key": key}), encoding="utf-8")
        try:
            token_path.chmod(0o600)
        except OSError:
            pass
        return
    if not token_path.exists():
        raise FileNotFoundError(
            "Missing Kaggle credentials. Create a Kaggle API token and provide it as "
            "KAGGLE_USERNAME/KAGGLE_KEY env vars or upload kaggle.json to ~/.kaggle/kaggle.json."
        )


def download_kaggle_dataset(slug: str, output_dir: Path, marker_glob: str) -> None:
    if list(output_dir.rglob(marker_glob)):
        print(f"Dataset already present: {slug} -> {output_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "datasets", "download", "-d", slug, "-p", str(output_dir), "--unzip"])


def ensure_raw_datasets(raw_dir: Path, skip_download: bool) -> None:
    if skip_download:
        return
    ensure_kaggle_token()
    download_kaggle_dataset(HAM10000_SLUG, raw_dir / "ham10000", "HAM10000_metadata.csv")
    download_kaggle_dataset(ISIC_2019_SLUG, raw_dir / "isic2019", "*GroundTruth*.csv")
    download_kaggle_dataset(PAD_UFES_SLUG, raw_dir / "pad_ufes20", "metadata.csv")


def find_first(root: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    return None


def image_index(root: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            indexed.setdefault(path.stem, path)
    return indexed


# --------------------------------------------------------------------------
# Sample collection (order and dedupe identical to runs 1 and 2)
# --------------------------------------------------------------------------


def clean(value: object) -> str:
    import pandas as pd

    return "" if value is None or pd.isna(value) else str(value).strip()


def collect_ham10000(root: Path) -> list[Sample]:
    import pandas as pd

    metadata = find_first(root, ("HAM10000_metadata.csv", "ham10000_metadata.csv"))
    if metadata is None:
        raise FileNotFoundError(f"Cannot find HAM10000_metadata.csv under {root}")
    images = image_index(root)
    samples: list[Sample] = []
    for row in pd.read_csv(metadata).itertuples(index=False):
        image_id = clean(getattr(row, "image_id", ""))
        class_name = HAM_DX_MAP.get(clean(getattr(row, "dx", "")).lower())
        path = images.get(image_id)
        if class_name and path:
            samples.append(
                Sample(path, class_name, "ham10000", f"ham10000:{image_id}", clean(getattr(row, "lesion_id", "")))
            )
    return samples


def isic_lesion_ids(root: Path) -> dict[str, str]:
    import pandas as pd

    for meta_path in sorted(root.rglob("*Metadata*.csv")) + sorted(root.rglob("*metadata*.csv")):
        meta_df = pd.read_csv(meta_path)
        image_col = next((c for c in ("image", "image_id", "Image", "ID") if c in meta_df.columns), None)
        if image_col is None or "lesion_id" not in meta_df.columns:
            continue
        return {clean(getattr(r, image_col)): clean(getattr(r, "lesion_id")) for r in meta_df.itertuples(index=False)}
    return {}


def collect_isic2019(root: Path) -> list[Sample]:
    import pandas as pd

    candidates = sorted(root.rglob("*GroundTruth*.csv")) + sorted(root.rglob("*groundtruth*.csv"))
    images = image_index(root)
    if candidates:
        df = pd.read_csv(candidates[0])
        image_column = next((c for c in ("image", "image_id", "Image", "ID") if c in df.columns), None)
        if image_column is not None:
            lesion_by_image = isic_lesion_ids(root)
            available = [c for c in ISIC_COLUMN_MAP if c in df.columns]
            samples: list[Sample] = []
            for row in df.itertuples(index=False):
                image_id = str(getattr(row, image_column)).strip()
                scores = [(c, float(getattr(row, c))) for c in available]
                if not scores:
                    continue
                best_column, best_score = max(scores, key=lambda item: item[1])
                path = images.get(image_id)
                if best_score > 0 and path:
                    samples.append(
                        Sample(
                            path, ISIC_COLUMN_MAP[best_column], "isic2019",
                            f"isic2019:{image_id}", lesion_by_image.get(image_id, ""),
                        )
                    )
            if samples:
                return samples

    samples = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            folder_key = path.parent.name.strip().lower().replace(" ", "_").replace("-", "_")
            class_name = FOLDER_NAME_MAP.get(folder_key)
            if class_name:
                samples.append(Sample(path, class_name, "isic2019", f"isic2019:{path.stem}"))
    return samples


def collect_pad_ufes20(root: Path) -> list[Sample]:
    import pandas as pd

    metadata = find_first(root, ("metadata.csv",))
    if metadata is None:
        raise FileNotFoundError(f"Cannot find metadata.csv under {root}")
    images = image_index(root)
    samples: list[Sample] = []
    for row in pd.read_csv(metadata).itertuples(index=False):
        image_id = clean(getattr(row, "img_id", ""))
        class_name = PAD_UFES_DIAGNOSTIC_MAP.get(clean(getattr(row, "diagnostic", "")).upper())
        path = images.get(Path(image_id).stem)
        if class_name and path:
            samples.append(
                Sample(
                    path, class_name, "pad_ufes20", f"pad_ufes20:{image_id}",
                    clean(getattr(row, "lesion_id", "")), clean(getattr(row, "patient_id", "")),
                )
            )
    return samples


def dedupe_samples(samples: list[Sample]) -> list[Sample]:
    deduped: dict[tuple[str, str], Sample] = {}
    source_priority = {"isic2019": 0, "pad_ufes20": 1, "ham10000": 2}
    for sample in samples:
        key = (sample.path.stem, sample.class_name)
        existing = deduped.get(key)
        if existing is None or source_priority[sample.source] < source_priority[existing.source]:
            deduped[key] = sample
    return list(deduped.values())


def build_group_lookup(ham: list[Sample], isic: list[Sample], pad: list[Sample]) -> dict[str, str]:
    """Image stem -> lesion group. HAM10000 ids win over ISIC 2019 metadata for shared images."""
    lookup: dict[str, str] = {}
    for sample in pad:
        if sample.lesion_id:
            lookup[sample.path.stem] = f"pad:{sample.lesion_id}"
    for sample in isic:
        if sample.lesion_id:
            lookup[sample.path.stem] = f"lid:{sample.lesion_id}"
    for sample in ham:
        if sample.lesion_id:
            lookup[sample.path.stem] = f"lid:{sample.lesion_id}"
    if not any(sample.lesion_id for sample in isic):
        print("WARNING: no ISIC 2019 lesion_id metadata found; ISIC-only images are grouped per image.")
    return lookup


def group_of(stem: str, lookup: dict[str, str]) -> str:
    return lookup.get(stem, f"img:{stem}")


# --------------------------------------------------------------------------
# Google Drive and ISIC Archive photos
# --------------------------------------------------------------------------


def mount_drive_if_colab(args) -> bool:
    if args.no_drive:
        return False
    try:
        from google.colab import drive  # type: ignore
    except ImportError:
        return False
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    return True


def warn_if_not_on_drive(path: Path, label: str) -> None:
    if not str(path).startswith("/content/drive/"):
        banner = "!" * 78
        print(f"\n{banner}\nWARNING: {label} is NOT on Google Drive: {path}\n"
              f"Everything written there is lost when the Colab session ends.\n{banner}\n")


def locate_manifest(args, workdir: Path) -> Path:
    """Folder holding both manifest files; downloads them from GitHub as a last resort."""
    import urllib.request

    here = Path(globals().get("__file__", Path.cwd() / "x")).resolve().parent
    candidates = [Path(args.manifest_dir)] if args.manifest_dir else []
    candidates += [
        Path(args.drive_root) / "manifest", workdir / "manifest", Path("/content/manifest"), Path("/content"),
        Path.cwd(), Path.cwd() / "data", here / "data",
    ]
    for folder in candidates:
        if all((folder / name).exists() for name in MANIFEST_FILES):
            print(f"Manifest: {folder}")
            return folder
    target = workdir / "manifest"
    target.mkdir(parents=True, exist_ok=True)
    try:
        for name in MANIFEST_FILES:
            urllib.request.urlretrieve(f"{args.manifest_url_base}/{name}", target / name)
        print(f"Manifest downloaded from {args.manifest_url_base}")
        return target
    except Exception as exc:
        raise FileNotFoundError(
            f"Manifest not found ({exc}). Upload {', '.join(MANIFEST_FILES)} from backend/colab/data/ "
            f"to {Path(args.drive_root) / 'manifest'} or pass --manifest-dir."
        ) from exc


def _fetch_resized(job: tuple[str, str, int]) -> tuple[str, str]:
    import io
    import urllib.request

    from PIL import Image

    url, destination, resize_to = job
    if Path(destination).exists():
        return destination, ""
    error = ""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            with Image.open(io.BytesIO(data)) as img:
                img = img.convert("RGB")
                if max(img.size) > resize_to:
                    img.thumbnail((resize_to, resize_to), Image.LANCZOS)
                partial = destination + ".part"
                img.save(partial, "JPEG", quality=92)
            os.replace(partial, destination)
            return destination, ""
        except Exception as exc:  # network hiccups, throttling
            error = str(exc)
            time.sleep(2 * (attempt + 1))
    return destination, error


def ensure_archive_photos(new_manifest, archive_dir: Path, tar_path: Path, args) -> set[str]:
    """Downloads (or restores from the Drive tar) the selected archive photos at <= resize_to px."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    from tqdm import tqdm

    marker = archive_dir / "COMPLETE"
    if not marker.exists() and tar_path.exists():
        print(f"Restoring archive photos from {tar_path} ...")
        archive_dir.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tar:
            try:
                tar.extractall(archive_dir.parent, filter="data")
            except TypeError:  # Python < 3.12
                tar.extractall(archive_dir.parent)
    archive_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (row["url"], str(archive_dir / f"{row['isic_id']}.jpg"), args.resize_to)
        for row in new_manifest[["url", "isic_id"]].to_dict("records")
        if not (archive_dir / f"{row['isic_id']}.jpg").exists()
    ]
    failures: list[tuple[str, str]] = []
    if jobs:
        print(f"Downloading {len(jobs)} ISIC Archive photos with {args.download_threads} threads ...")
        with ThreadPoolExecutor(args.download_threads) as pool:
            for destination, error in tqdm(pool.map(_fetch_resized, jobs), total=len(jobs), desc="ISIC Archive"):
                if error:
                    failures.append((destination, error))
    available = {p.stem for p in archive_dir.glob("*.jpg")}
    missing = len(new_manifest) - len(available & set(new_manifest["isic_id"]))
    print(f"Archive photos available: {len(available)}; missing: {missing}")
    if failures:
        print(f"WARNING: {len(failures)} downloads failed, e.g. {failures[:3]}")
    if missing <= 0.01 * len(new_manifest):
        marker.write_text(f"{len(available)} photos", encoding="utf-8")
        if not tar_path.exists():
            tar_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Saving the archive photos to {tar_path} for later sessions ...")
            partial = tar_path.with_name(tar_path.name + ".part")
            with tarfile.open(partial, "w") as tar:
                tar.add(archive_dir, arcname=archive_dir.name)
            os.replace(partial, tar_path)
    else:
        print("WARNING: more than 1% of archive photos missing; rerun the cell to retry the downloads.")
    return available


def add_archive_samples(
    samples: list[Sample], membership: dict[str, str], lookup: dict[str, str],
    new_manifest, current_manifest, archive_dir: Path, available: set[str],
) -> tuple[list[Sample], dict]:
    """New archive photos go to train unless their archive lesion belongs to a val/test photo.

    Mutates `membership` and `lookup`; returns the added samples and a report.
    """
    archive_lesion_of = {
        row["isic_id"]: row["lesion_id"]
        for row in current_manifest.to_dict("records") if isinstance(row["lesion_id"], str)
    }
    split_of_stem = {}
    for sample in samples:
        split = membership.get(sample.key)
        if split:
            split_of_stem[sample.path.stem] = split
    held_out_lesions, train_lesion_group = set(), {}
    for stem, split in split_of_stem.items():
        lesion = archive_lesion_of.get(stem)
        if not lesion:
            continue
        if split in ("val", "test"):
            held_out_lesions.add(lesion)
        else:
            train_lesion_group[lesion] = group_of(stem, lookup)

    added: list[Sample] = []
    report = {"selected": len(new_manifest), "not_downloaded": 0, "dropped_val_test_lesion": 0,
              "joined_existing_train_lesion": 0, "added_per_class": {}, "dropped_per_class": {}}
    existing_stems = {s.path.stem for s in samples}
    for row in new_manifest.to_dict("records"):
        isic_id, class_name = row["isic_id"], row["class"]
        if isic_id not in available:
            report["not_downloaded"] += 1
            continue
        if isic_id in existing_stems or class_name not in APP_CLASSES:
            continue
        lesion = row["lesion_id"] if isinstance(row["lesion_id"], str) else ""
        if lesion and lesion in held_out_lesions:
            report["dropped_val_test_lesion"] += 1
            report["dropped_per_class"][class_name] = report["dropped_per_class"].get(class_name, 0) + 1
            continue
        sample = Sample(archive_dir / f"{isic_id}.jpg", class_name, "isic_archive", f"isic_archive:{isic_id}", lesion)
        if lesion and lesion in train_lesion_group:
            lookup[isic_id] = train_lesion_group[lesion]
            report["joined_existing_train_lesion"] += 1
        elif lesion:
            lookup[isic_id] = f"arch:{lesion}"
        membership[sample.key] = "train"
        added.append(sample)
        report["added_per_class"][class_name] = report["added_per_class"].get(class_name, 0) + 1

    # Hard guarantee: no train photo shares an archive lesion with val/test.
    leaked = [s for s in added if s.lesion_id and s.lesion_id in held_out_lesions]
    if leaked:
        raise RuntimeError(f"{len(leaked)} archive photos of val/test lesions reached train.")
    report["val_test_photos_with_archive_lesion_id"] = sum(
        1 for stem, split in split_of_stem.items() if split in ("val", "test") and stem in archive_lesion_of
    )
    return added, report


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


def assign_splits(
    samples: list[Sample], lookup: dict[str, str], seed: int, max_val: int, max_test: int, train_cap: int | None
) -> tuple[dict[str, str], dict[str, dict]]:
    """Sample key -> split, identical to runs 1 and 2; train_cap=None means no cap."""
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(group_of(sample.path.stem, lookup), []).append(sample)

    rng = random.Random(seed)
    membership: dict[str, str] = {}
    manifest: dict[str, dict] = {}
    for class_name in APP_CLASSES:
        class_groups = [g for g in groups.values() if g[0].class_name == class_name]
        rng.shuffle(class_groups)
        n = sum(len(g) for g in class_groups)
        val_target = min(max_val, max(1, round(n * 0.10)))
        test_target = min(max_test, max(1, round(n * 0.10)))

        counts = {"val": 0, "test": 0, "train": 0}
        for group in class_groups:
            if counts["val"] < val_target:
                split = "val"
            elif counts["test"] < test_target:
                split = "test"
            elif train_cap is None or counts["train"] < train_cap:
                split = "train"
            else:
                continue
            counts[split] += len(group)
            for sample in group:
                membership[sample.key] = split

        manifest[class_name] = {
            "raw_images": n,
            "lesion_groups": len(class_groups),
            "multi_image_groups": sum(1 for g in class_groups if len(g) > 1),
            **{f"{k}_images": v for k, v in counts.items()},
        }
    return membership, manifest


def membership_signature(membership: dict[str, str], samples: list[Sample], resize_to: int) -> str:
    by_key = {s.key: s for s in samples}
    lines = sorted(f"{split}|{by_key[k].class_name}|{by_key[k].path.stem}" for k, split in membership.items())
    digest = hashlib.sha256("\n".join(lines).encode("utf-8"))
    digest.update(f"resize={resize_to}".encode("utf-8"))
    return digest.hexdigest()


def _write_one(job: tuple[str, str, int]) -> None:
    from PIL import Image

    src, dst, resize_to = job
    with Image.open(src) as img:
        img = img.convert("RGB")
        if max(img.size) > resize_to:
            img.thumbnail((resize_to, resize_to), Image.LANCZOS)
        img.save(dst, "JPEG", quality=92)


def write_dataset(
    samples: list[Sample], membership: dict[str, str], manifest: dict, output_dir: Path, signature: str, args
) -> None:
    from multiprocessing import Pool

    from tqdm import tqdm

    if output_dir.exists():
        shutil.rmtree(output_dir)
    by_key = {s.key: s for s in samples}
    jobs = []
    for key, split in membership.items():
        sample = by_key[key]
        destination = output_dir / split / sample.class_name
        destination.mkdir(parents=True, exist_ok=True)
        jobs.append((str(sample.path), str(destination / f"{sample.path.stem}.jpg"), args.resize_to))
    with Pool(max(1, args.workers)) as pool:
        for _ in tqdm(pool.imap_unordered(_write_one, jobs, chunksize=64), total=len(jobs), desc="Writing dataset"):
            pass
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "split_signature.txt").write_text(signature, encoding="utf-8")


def split_items(data_dir: Path, split: str) -> list[tuple[str, int]]:
    """(relative id 'class/stem', class index) in torchvision ImageFolder order."""
    from torchvision import datasets

    dataset = datasets.ImageFolder(data_dir / split)
    if dataset.classes != CLASSES:
        raise RuntimeError(f"{split}: unexpected class folders {dataset.classes}")
    return [(f"{Path(p).parent.name}/{Path(p).stem}", idx) for p, idx in dataset.samples]


def stem_of(item_id: str) -> str:
    return item_id.split("/", 1)[1]


# --------------------------------------------------------------------------
# Leakage guard
# --------------------------------------------------------------------------


_POP8 = None


def popcount64(values):
    import numpy as np

    global _POP8
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    if _POP8 is None:
        _POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    as_bytes = values.view(np.uint8).reshape(*values.shape, 8)
    return _POP8[as_bytes].sum(axis=-1)


def dct_hash256(gray64) -> list[int]:
    """256-bit DCT hash (16x16 lowest frequencies of a 64x64 grayscale image) as 4 uint64 words."""
    import numpy as np
    from scipy.fft import dct

    coeffs = dct(dct(gray64, axis=0, norm="ortho"), axis=1, norm="ortho")[:16, :16].flatten()
    bits = np.packbits(coeffs > np.median(coeffs[1:]))
    return [int.from_bytes(bits[i : i + 8].tobytes(), "big") for i in range(0, 32, 8)]


def gray64(img):
    import numpy as np
    from PIL import Image

    return np.asarray(img.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32)


def dihedral_hashes(img) -> list[list[int]]:
    """Hash of the image in all 8 orientations; index 0 is the image as given."""
    import numpy as np

    gray = gray64(img)
    hashes = []
    for k in range(4):
        rotated = np.rot90(gray, k)
        hashes.append(dct_hash256(rotated))
        hashes.append(dct_hash256(np.fliplr(rotated)))
    return hashes


def hash_file(path: str) -> list[list[int]]:
    from PIL import Image

    with Image.open(path) as img:
        return dihedral_hashes(img.convert("RGB"))


def synthetic_copy_hashes(job: tuple[str, int]) -> list[list[int]]:
    """Hashes of a plausible duplicate of the photo: trimmed, resized, re-encoded, rotated/flipped."""
    import io

    from PIL import Image

    path, seed = job
    rng = random.Random(seed)
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        trim = rng.uniform(0.0, 0.04)
        img = img.crop((int(w * trim), int(h * trim), w - int(w * trim), h - int(h * trim)))
        scale = rng.uniform(0.5, 0.9)
        img = img.resize((max(32, int(img.width * scale)), max(32, int(img.height * scale))), Image.BILINEAR)
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", quality=rng.randint(60, 85))
        buffer.seek(0)
        copy_img = Image.open(buffer).convert("RGB")
        k = rng.randrange(4)
        if k:
            copy_img = copy_img.transpose((None, Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270)[k])
        if rng.random() < 0.5:
            copy_img = copy_img.transpose(Image.FLIP_LEFT_RIGHT)
        return dihedral_hashes(copy_img)


def parallel_map(fn, jobs: list, workers: int, desc: str):
    from multiprocessing import Pool

    from tqdm import tqdm

    with Pool(max(1, workers)) as pool:
        return list(tqdm(pool.imap(fn, jobs, chunksize=64), total=len(jobs), desc=desc))


def nearest_distance(query, reference, exclude=None, chunk: int = 16):
    """Min Hamming distance (256 bits) of each query, in any of its 8 orientations, to the references.

    query: (n, 8, 4) uint64, reference: (m, 4) uint64 (orientation 0),
    exclude: optional function(start, stop) -> (c, m) bool mask of references to ignore.
    """
    import numpy as np

    n = len(query)
    best = np.full(n, 256, dtype=np.int64)
    best_idx = np.full(n, -1, dtype=np.int64)
    if len(reference) == 0:
        return best, best_idx
    for start in range(0, n, chunk):
        q = query[start : start + chunk]
        dist = popcount64(q[:, :, None, :] ^ reference[None, None, :, :]).sum(axis=-1).min(axis=1)  # (c, m)
        if exclude is not None:
            dist = np.where(exclude(start, start + len(q)), 256, dist)
        best[start : start + len(q)] = dist.min(axis=1)
        best_idx[start : start + len(q)] = dist.argmin(axis=1)
    return best, best_idx


def calibrate_duplicate_threshold(items, data_dir, lookup, train_hashes, args, rng) -> dict:
    """Threshold from synthetic copies (positives) vs nearest other-lesion photos (negatives)."""
    import numpy as np

    train_ids = [i for i, _ in items["train"]]
    train_groups = np.array([group_of(stem_of(i), lookup) for i in train_ids])
    train_classes = np.array([c for _, c in items["train"]])
    sample = rng.choice(len(train_ids), size=min(args.dup_calibration_sample, len(train_ids)), replace=False)
    reference = train_hashes[:, 0, :]

    # Negatives: nearest photo of another lesion AND another class. Unlabelled copies inside train
    # (same class, different or missing lesion_id) would otherwise count as false matches and
    # push the threshold below zero.
    def unrelated_only(a: int, b: int):
        rows = sample[a:b]
        return (train_groups[rows][:, None] == train_groups[None, :]) | (train_classes[rows][:, None] == train_classes[None, :])

    null_nn, null_idx = nearest_distance(train_hashes[sample], reference, exclude=unrelated_only)
    same_class_nn, same_class_idx = nearest_distance(
        train_hashes[sample], reference, exclude=lambda a, b: train_groups[sample[a:b]][:, None] == train_groups[None, :]
    )
    copies = parallel_map(
        synthetic_copy_hashes,
        [(str(data_dir / "train" / f"{train_ids[i]}.jpg"), int(args.seed + i)) for i in sample],
        args.workers, "Synthetic duplicate hashes",
    )
    copy_hashes = np.array(copies, dtype=np.uint64)  # (k, 8, 4)
    positive = popcount64(copy_hashes ^ reference[sample][:, None, :]).sum(axis=-1).min(axis=1)

    threshold = -1
    for t in range(0, 257):
        if (null_nn <= t).mean() <= args.dup_false_match_rate:
            threshold = t
        else:
            break
    sensitivity = float((positive <= threshold).mean()) if threshold >= 0 else 0.0
    usable = threshold >= 0 and sensitivity >= args.dup_min_sensitivity
    within = (same_class_nn <= threshold) if threshold >= 0 else np.zeros(len(sample), dtype=bool)
    return {
        "hash": "256-bit DCT of 64x64 grayscale, 8 orientations",
        "calibration_photos": int(len(sample)),
        "threshold_bits": threshold,
        "false_match_rate_target": args.dup_false_match_rate,
        "false_match_rate_at_threshold_other_class": float((null_nn <= threshold).mean()) if threshold >= 0 else None,
        "sensitivity_on_synthetic_copies": sensitivity,
        "usable": bool(usable),
        "synthetic_copy_distance_quantiles": {q: float(np.quantile(positive, q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "other_lesion_other_class_nn_distance_quantiles": {
            q: float(np.quantile(null_nn, q)) for q in (0.0, 0.001, 0.01, 0.1, 0.5)
        },
        # Same class, other lesion, within the threshold: true unlabelled copies inside train plus false matches.
        "train_photos_with_same_class_other_lesion_match": int(within.sum()),
        "same_class_other_lesion_matches": [
            {"photo": train_ids[sample[p]], "match": train_ids[same_class_idx[p]], "bits": int(same_class_nn[p])}
            for p in np.flatnonzero(within)[:30]
        ],
    }


def run_leakage_guard(items, data_dir, lookup, patient_by_stem, args, rng) -> tuple[dict, dict]:
    """Returns (excluded ids per split with reason, report)."""
    import numpy as np

    # (a) lesion groups
    groups = {s: {group_of(stem_of(i), lookup) for i, _ in items[s]} for s in ("train", "val", "test")}
    overlaps = {
        "train&val": len(groups["train"] & groups["val"]),
        "train&test": len(groups["train"] & groups["test"]),
        "val&test": len(groups["val"] & groups["test"]),
    }
    print(f"[leakage a] lesion-group overlap between splits: {overlaps}")
    if any(overlaps.values()):
        raise RuntimeError(f"Lesion groups cross split boundaries: {overlaps}. Delete {data_dir} and rebuild.")

    # (b) PAD-UFES-20 patients
    def patients(split: str) -> set[str]:
        return {patient_by_stem[stem_of(i)] for i, _ in items[split] if patient_by_stem.get(stem_of(i))}

    train_patients, val_patients = patients("train"), patients("val")
    excluded: dict[str, dict[str, str]] = {"val": {}, "test": {}}
    for i, _ in items["val"]:
        if patient_by_stem.get(stem_of(i)) in train_patients:
            excluded["val"][i] = "pad_patient_in_train"
    for i, _ in items["test"]:
        patient = patient_by_stem.get(stem_of(i))
        if patient in train_patients:
            excluded["test"][i] = "pad_patient_in_train"
        elif patient in val_patients:
            excluded["test"][i] = "pad_patient_in_val"
    print(f"[leakage b] PAD-UFES-20 patient overlap: val {len(excluded['val'])}, test {len(excluded['test'])} excluded")

    # (c) calibrated duplicate check
    hashes = {
        s: np.array(
            parallel_map(hash_file, [str(data_dir / s / f"{i}.jpg") for i, _ in items[s]], args.workers, f"Hashes {s}"),
            dtype=np.uint64,
        )
        for s in ("train", "val", "test")
    }
    calibration = calibrate_duplicate_threshold(items, data_dir, lookup, hashes["train"], args, rng)
    print(
        f"[leakage c] duplicate threshold {calibration['threshold_bits']} bits: false matches "
        f"{calibration['false_match_rate_at_threshold_other_class']}, sensitivity on synthetic copies "
        f"{calibration['sensitivity_on_synthetic_copies']:.3f}"
    )
    duplicate_report: dict = {"calibration": calibration}
    if calibration["threshold_bits"] < 0:
        print(
            "WARNING: even identical hashes occur between different lesions more often than allowed "
            "(see leakage_audit.json); the duplicate check excludes nothing. Rely on (a), (b) and the memorisation check."
        )
    else:
        if not calibration["usable"]:
            print(
                f"WARNING: duplicate check sensitivity {calibration['sensitivity_on_synthetic_copies']:.2f} is below "
                f"{args.dup_min_sensitivity}; it still excludes what it finds, but may miss heavily edited copies."
            )
        t = calibration["threshold_bits"]
        train_ids = [i for i, _ in items["train"]]
        val_ids = [i for i, _ in items["val"]]
        checks = [
            ("val", hashes["train"][:, 0, :], train_ids, "train"),
            ("test", np.concatenate([hashes["train"][:, 0, :], hashes["val"][:, 0, :]]), train_ids + val_ids, "train_or_val"),
        ]
        matched: dict[str, list] = {}
        for split, reference, reference_ids, label in checks:
            dist, idx = nearest_distance(hashes[split], reference)
            split_ids = [i for i, _ in items[split]]
            matched[split] = []
            for position in np.flatnonzero(dist <= t):
                query_id, match_id = split_ids[position], reference_ids[idx[position]]
                excluded[split][query_id] = f"duplicate_of_{label}"
                matched[split].append({"id": query_id, "matches": match_id, "bits": int(dist[position]),
                                       "same_class": query_id.split("/")[0] == match_id.split("/")[0]})
            duplicate_report[split] = {
                "duplicates": len(matched[split]),
                "same_class_share": (sum(m["same_class"] for m in matched[split]) / len(matched[split]))
                if matched[split] else None,
                "pairs": sorted(matched[split], key=lambda m: m["bits"]),
            }
        contaminated = {group_of(stem_of(m["id"]), lookup) for s in matched for m in matched[s]}
        propagated = 0
        for split in ("val", "test"):
            for i, _ in items[split]:
                if i not in excluded[split] and group_of(stem_of(i), lookup) in contaminated:
                    excluded[split][i] = "same_lesion_as_duplicate"
                    propagated += 1
        duplicate_report["other_photos_of_same_lesions_excluded"] = propagated
        print(
            f"[leakage c] duplicates: val {duplicate_report['val']['duplicates']}, test "
            f"{duplicate_report['test']['duplicates']}, plus {propagated} other photos of those lesions"
        )

    report = {
        "lesion_group_overlaps": overlaps,
        "excluded_counts": {s: len(excluded[s]) for s in ("val", "test")},
        "excluded_by_reason": {
            s: {r: sum(1 for v in excluded[s].values() if v == r) for r in sorted(set(excluded[s].values()))}
            for s in ("val", "test")
        },
        "excluded_ids": {s: dict(sorted(excluded[s].items())) for s in ("val", "test")},
        "duplicates": duplicate_report,
    }
    return excluded, report


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_transform(imgsz: int):
    """Identical to backend/main.py."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class RandomDihedral:
    """One of the 8 rotations/flips of the square, uniformly."""

    def __call__(self, img):
        from PIL import Image

        k = random.randrange(4)
        if k:
            img = img.transpose((None, Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270)[k])
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return img


def train_transform(imgsz: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(imgsz, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
            RandomDihedral(),
            transforms.RandomApply(
                [transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1))], p=0.85
            ),
            transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2, 0.04)], p=0.75),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.14), ratio=(0.5, 2.0), value=0),
        ]
    )


def lesion_balanced_weights(train_items: list[tuple[str, int]], lookup: dict[str, str], power: float) -> list[float]:
    """P(class) ~ lesions_in_class^(1-power); uniform lesion within class; uniform photo within lesion."""
    lesion_size: dict[str, int] = {}
    class_lesions: dict[int, set] = {}
    for item_id, class_idx in train_items:
        group = group_of(stem_of(item_id), lookup)
        lesion_size[group] = lesion_size.get(group, 0) + 1
        class_lesions.setdefault(class_idx, set()).add(group)
    class_mass = {c: len(g) ** (1 - power) for c, g in class_lesions.items()}
    total_mass = sum(class_mass.values())
    weights = []
    for item_id, class_idx in train_items:
        group = group_of(stem_of(item_id), lookup)
        weights.append(class_mass[class_idx] / total_mass / len(class_lesions[class_idx]) / lesion_size[group])
    return weights


class WeightEma:
    """Exponential moving average of all floating-point weights and buffers."""

    def __init__(self, model, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    def update(self, model, step: int) -> None:
        import torch

        decay = min(self.decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for ema_value, value in zip(self.module.state_dict().values(), model.state_dict().values()):
                if ema_value.dtype.is_floating_point:
                    ema_value.mul_(decay).add_(value.detach(), alpha=1 - decay)
                else:
                    ema_value.copy_(value)


def make_grad_scaler(device: str):
    import torch

    if not device.startswith("cuda"):
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def predict_logits(model, loader, device: str, hflip: bool = False):
    """(logits, labels) with fp16 + channels_last on CUDA, optionally averaged with the flipped view."""
    import torch

    cuda = device.startswith("cuda")
    logits, labels = [], []
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            if cuda:
                images = images.contiguous(memory_format=torch.channels_last)
            output = model(images).float()
            if hflip:
                output = 0.5 * (output + model(torch.flip(images, dims=[3])).float())
            logits.append(output.cpu())
            labels.append(targets)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def balanced_accuracy_np(preds, labels) -> float:
    import numpy as np

    recalls = [float((preds[labels == c] == c).mean()) for c in np.unique(labels)]
    return float(np.mean(recalls)) if recalls else float("nan")


def write_highres_dataset(samples: list[Sample], membership: dict[str, str], output_dir: Path,
                          train_classes: tuple[str, ...], args) -> None:
    """Second copy of the dataset at --hi-resize-to: train holds only the specialist classes,
    val and test hold everything, because the head scores whatever the pair routes to it."""
    from multiprocessing import Pool

    from tqdm import tqdm

    if output_dir.exists():
        shutil.rmtree(output_dir)
    by_key = {s.key: s for s in samples}
    jobs = []
    for key, split in membership.items():
        sample = by_key[key]
        if split == "train" and sample.class_name not in train_classes:
            continue
        destination = output_dir / split / sample.class_name
        destination.mkdir(parents=True, exist_ok=True)
        jobs.append((str(sample.path), str(destination / f"{sample.path.stem}.jpg"), args.hi_resize_to))
    with Pool(max(1, args.workers)) as pool:
        for _ in tqdm(pool.imap_unordered(_write_one, jobs, chunksize=64), total=len(jobs), desc="Writing 640 px copy"):
            pass


def highres_signature(membership: dict[str, str], samples: list[Sample], args) -> str:
    digest = hashlib.sha256(membership_signature(membership, samples, args.hi_resize_to).encode("utf-8"))
    digest.update(f"train_classes={','.join(TRIANGLE)}".encode("utf-8"))
    return digest.hexdigest()


def build_loaders(data_dir: Path, imgsz: int, items: dict, excluded: dict, lookup: dict, recipe: dict, args):
    """Train loader with the lesion-uniform class-balanced sampler, and the clean-val loader."""
    import numpy as np
    import torch
    from torchvision import datasets

    train_set = datasets.ImageFolder(data_dir / "train", transform=train_transform(imgsz))
    val_set = datasets.ImageFolder(data_dir / "val", transform=eval_transform(imgsz))
    if train_set.classes != CLASSES or val_set.classes != CLASSES:
        raise RuntimeError(f"Unexpected class folders: {train_set.classes}")
    weights = lesion_balanced_weights(items["train"], lookup, recipe["class_balance_power"])
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=recipe["samples_per_epoch"], replacement=True)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=recipe["batch"], sampler=sampler, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_keep = [p for p, (i, _) in enumerate(items["val"]) if i not in excluded["val"]]
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(val_set, val_keep), batch_size=64, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    val_labels = np.array([items["val"][p][1] for p in val_keep])
    return train_loader, val_loader, val_labels


def subtask_train_loader(data_dir: Path, imgsz: int, classes: tuple[str, ...], lookup: dict, args):
    """Training batches of one specialist head: only its classes, lesion-uniform and class-balanced."""
    import torch
    from torchvision import datasets

    dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform(imgsz))
    keep = [i for i, (_, target) in enumerate(dataset.samples) if dataset.classes[target] in classes]
    local = {c: i for i, c in enumerate(classes)}
    items = [(f"{dataset.classes[dataset.samples[i][1]]}/{Path(dataset.samples[i][0]).stem}",
              local[dataset.classes[dataset.samples[i][1]]]) for i in keep]
    weights = lesion_balanced_weights(items, lookup, 1.0)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=max(1, len(keep)), replacement=True
    )
    subset = torch.utils.data.Subset(dataset, keep)
    loader = torch.utils.data.DataLoader(
        subset, batch_size=args.subtask_batch, sampler=sampler, num_workers=max(1, args.workers // 2),
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    # ImageFolder targets are global; the head predicts positions inside `classes`.
    remap = [local.get(name, -1) for name in dataset.classes]
    return loader, remap


def subtask_val_loader(data_dir: Path, imgsz: int, classes: tuple[str, ...], items: dict, excluded: dict, args):
    """Clean-val photos of the head's classes, for monitoring during training."""
    import numpy as np
    import torch
    from torchvision import datasets

    dataset = datasets.ImageFolder(data_dir / "val", transform=eval_transform(imgsz))
    local = {c: i for i, c in enumerate(classes)}
    keep, labels = [], []
    for position, (item_id, target) in enumerate(items["val"]):
        name = dataset.classes[dataset.samples[position][1]]
        if name in local and item_id not in excluded["val"]:
            keep.append(position)
            labels.append(local[name])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, keep), batch_size=64, shuffle=False,
        num_workers=max(1, args.workers // 2), pin_memory=True,
    )
    return loader, np.array(labels)


def batchnorm_modules(model) -> list:
    import torch

    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


def recalibrate_batchnorm(model, loader, device: str, batches: int) -> int:
    """Recompute BatchNorm running statistics after weight averaging."""
    import torch

    modules = batchnorm_modules(model)
    if not modules or batches <= 0:
        return 0
    momenta = {}
    for module in modules:
        module.reset_running_stats()
        momenta[module] = module.momentum
        module.momentum = None  # cumulative moving average over the batches we feed
    model.train()
    seen = 0
    cuda = device.startswith("cuda")
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            if cuda:
                images = images.contiguous(memory_format=torch.channels_last)
            model(images, head="main")
            seen += 1
            if seen >= batches:
                break
    for module, momentum in momenta.items():
        module.momentum = momentum
    model.eval()
    return seen


def average_into(accumulator: dict | None, state: dict, count: int) -> dict:
    """Running mean of floating-point weights; integer buffers take the latest value."""
    if accumulator is None:
        return {k: v.detach().clone().float() if v.dtype.is_floating_point else v.detach().clone()
                for k, v in state.items()}
    for key, value in state.items():
        if value.dtype.is_floating_point:
            accumulator[key] += (value.detach().float() - accumulator[key]) / (count + 1)
        else:
            accumulator[key] = value.detach().clone()
    return accumulator


def cast_like(state: dict, reference: dict) -> dict:
    return {k: v.to(reference[k].dtype) if k in reference else v for k, v in state.items()}


def make_multitask_model(spec: dict, recipe: dict, pretrained: bool):
    """One backbone, three heads: 7 classes, the keratinocyte triangle, nevus vs melanoma."""
    import timm
    import torch

    class MultiTaskNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            name = recipe["pretrained_tag"] if pretrained else spec["backbone"]
            self.backbone = timm.create_model(
                name, pretrained=pretrained, num_classes=0,
                drop_rate=recipe["dropout"], drop_path_rate=recipe["drop_path"],
            )
            dim = self.backbone.num_features
            self.head_main = torch.nn.Linear(dim, len(CLASSES))
            self.head_tri = torch.nn.Linear(dim, len(TRIANGLE))
            self.head_mel = torch.nn.Linear(dim, len(MELANOCYTIC))

        def forward(self, x, head: str = "main"):
            features = self.backbone(x)
            if head == "all":
                return {"main": self.head_main(features), "tri": self.head_tri(features),
                        "mel": self.head_mel(features)}
            return {"main": self.head_main, "tri": self.head_tri, "mel": self.head_mel}[head](features)

    return MultiTaskNet()


def predict_head_logits(model, loader, device: str, head: str, hflip: bool = False):
    """(logits, labels) for one head, optionally averaged with the horizontally flipped view."""
    import torch

    cuda = device.startswith("cuda")
    logits, labels = [], []
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            if cuda:
                images = images.contiguous(memory_format=torch.channels_last)
            output = model(images, head=head).float()
            if hflip:
                output = 0.5 * (output + model(torch.flip(images, dims=[3]), head=head).float())
            logits.append(output.cpu())
            labels.append(targets)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def train_multitask(spec: dict, main_dir: Path, hi_dir: Path, export_dir: Path, items: dict, hi_items: dict,
                    excluded: dict, lookup: dict, args, device: str) -> dict:
    """Train the specialist: 7-class loss on every batch, plus the two head losses on their own."""
    import numpy as np
    import torch
    from timm.optim import create_optimizer_v2

    recipe = recipe_for(spec, args)
    key = spec["key"]
    state_path = export_dir / f"best_{key}_run7_train_state.pt"
    partial_path = export_dir / f"best_{key}_run7_partial.pt"
    print(f"\n=== Training {key} ({spec['backbone']}, multi-task): {recipe} ===")
    cuda = device.startswith("cuda")
    set_seed(spec["seed"])

    train_loader, val_loader, val_labels = build_loaders(main_dir, recipe["imgsz"], items, excluded, lookup, recipe, args)
    tri_loader, tri_remap = subtask_train_loader(hi_dir, recipe["tri_imgsz"], TRIANGLE, lookup, args)
    mel_loader, mel_remap = subtask_train_loader(main_dir, recipe["imgsz"], MELANOCYTIC, lookup, args)
    tri_val_loader, tri_val_labels = subtask_val_loader(hi_dir, recipe["tri_imgsz"], TRIANGLE, hi_items, excluded, args)
    mel_val_loader, mel_val_labels = subtask_val_loader(main_dir, recipe["imgsz"], MELANOCYTIC, items, excluded, args)
    print(f"Specialist batches: keratinocyte {len(tri_loader)} of {args.subtask_batch} at {recipe['tri_imgsz']} px "
          f"({args.hi_resize_to} px source), melanocytic {len(mel_loader)} at {recipe['imgsz']} px; "
          f"clean-val photos {len(tri_val_labels)} and {len(mel_val_labels)}")

    model = make_multitask_model(spec, recipe, pretrained=True).to(device)
    if cuda:
        model = model.to(memory_format=torch.channels_last)
    ema = WeightEma(model, recipe["ema_decay"])
    optimizer = create_optimizer_v2(model, opt="adamw", lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    for group in optimizer.param_groups:
        group["lr"] = recipe["lr"]
    steps_per_epoch = len(train_loader)
    total_steps = recipe["epochs"] * steps_per_epoch
    warmup_steps = max(1, recipe["warmup_epochs"] * steps_per_epoch)

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = make_grad_scaler(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=recipe["label_smoothing"])
    tri_map = torch.tensor(tri_remap, device=device)
    mel_map = torch.tensor(mel_remap, device=device)
    swa_start = max(1, int(math.ceil(args.swa_start_fraction * recipe["epochs"])))

    start_epoch, step = 1, 0
    best = {"score": -1.0, "epoch": 0, "stale": 0}
    history: list[dict] = []
    swa_state, swa_count, swa_epochs = None, 0, []
    if state_path.exists() and not args.retrain:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state.get("recipe") == recipe:
            model.load_state_dict(state["model"])
            ema.module.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            if scaler is not None and state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            start_epoch, step, best, history = state["epoch"] + 1, state["step"], state["best"], state["history"]
            swa_state, swa_count, swa_epochs = state.get("swa"), state.get("swa_count", 0), state.get("swa_epochs", [])
            print(f"Resuming {key} from epoch {start_epoch} (best score {best['score']:.4f})")
        else:
            print("Training state recipe differs from the current one; starting from scratch.")

    def endless(loader):
        while True:
            for batch in loader:
                yield batch

    tri_stream, mel_stream = endless(tri_loader), endless(mel_loader)

    for epoch in range(start_epoch, recipe["epochs"] + 1):
        if best["stale"] >= recipe["patience"]:
            break
        model.train()
        started = time.time()
        totals = {"main": 0.0, "tri": 0.0, "mel": 0.0}
        running_correct, seen, subtask_steps = 0, 0, 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            if cuda:
                images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
                outputs = model(images, head="main")
                loss = criterion(outputs, labels)
                losses = {"main": float(loss.item())}
                if step % max(1, recipe["subtask_every"]) == 0:
                    for name, (stream, mapping, weight, head) in {
                        "tri": (tri_stream, tri_map, recipe["lambda_tri"], "tri"),
                        "mel": (mel_stream, mel_map, recipe["lambda_mel"], "mel"),
                    }.items():
                        sub_images, sub_labels = next(stream)
                        sub_images = sub_images.to(device, non_blocking=True)
                        if cuda:
                            sub_images = sub_images.contiguous(memory_format=torch.channels_last)
                        sub_targets = mapping[sub_labels.to(device, non_blocking=True)]
                        sub_loss = criterion(model(sub_images, head=head), sub_targets)
                        loss = loss + weight * sub_loss
                        losses[name] = float(sub_loss.item())
                    subtask_steps += 1
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
            ema.update(model, step)
            step += 1
            for name, value in losses.items():
                totals[name] += value
            running_correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)

        scores = {}
        logits, _ = predict_head_logits(ema.module, val_loader, device, "main")
        scores["main"] = balanced_accuracy_np(logits.argmax(axis=1), val_labels)
        main_acc = float((logits.argmax(axis=1) == val_labels).mean())
        for name, loader, labels_np in (("tri", tri_val_loader, tri_val_labels), ("mel", mel_val_loader, mel_val_labels)):
            head_logits, _ = predict_head_logits(ema.module, loader, device, name)
            scores[name] = balanced_accuracy_np(head_logits.argmax(axis=1), labels_np)
        score = float(np.mean(list(scores.values())))
        record = {
            "epoch": epoch, "loss_main": totals["main"] / steps_per_epoch,
            "loss_tri": totals["tri"] / max(1, subtask_steps), "loss_mel": totals["mel"] / max(1, subtask_steps),
            "train_acc_augmented": running_correct / seen, "val_acc_main": main_acc,
            "val_balanced_main": scores["main"], "val_balanced_tri": scores["tri"], "val_balanced_mel": scores["mel"],
            "val_score": score, "seconds": round(time.time() - started),
        }
        history.append(record)
        improved = score > best["score"]
        if improved:
            best = {"score": score, "epoch": epoch, "stale": 0}
            torch.save({"model_state_dict": ema.module.state_dict()}, partial_path)
        else:
            best["stale"] += 1
        averaged = epoch >= swa_start
        if averaged:
            swa_state = average_into(swa_state, ema.module.state_dict(), swa_count)
            swa_count += 1
            swa_epochs.append(epoch)
        print(
            f"[{key}] epoch {epoch}/{recipe['epochs']}  loss {record['loss_main']:.3f}/"
            f"{record['loss_tri']:.3f}/{record['loss_mel']:.3f}  val 7kl {main_acc:.3f}/{scores['main']:.3f}  "
            f"trojkat {scores['tri']:.3f}  znamie-czerniak {scores['mel']:.3f}  score {score:.4f}"
            f"{'  *best*' if improved else ''}{'  +swa' if averaged else ''}  ({record['seconds']}s)"
        )
        torch.save(
            {
                "recipe": recipe, "epoch": epoch, "step": step, "best": best, "history": history,
                "model": model.state_dict(), "ema": ema.module.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "swa": swa_state, "swa_count": swa_count, "swa_epochs": swa_epochs,
            },
            state_path,
        )
        if best["stale"] >= recipe["patience"]:
            print(f"[{key}] early stopping after epoch {epoch} (patience {recipe['patience']})")

    def store(weights: dict, variant: str, extra: dict) -> None:
        save_multitask_checkpoint(variant_path(export_dir, key, variant), weights, spec, recipe, variant, extra)

    best_weights = torch.load(partial_path, map_location="cpu", weights_only=False)["model_state_dict"]
    store(best_weights, "best", {"checkpoint_epoch": best["epoch"], "val_score": best["score"], "history": history})
    store(ema.module.state_dict(), "last", {"checkpoint_epoch": history[-1]["epoch"], "history": history})
    swa_info = {"epochs_averaged": swa_epochs, "count": swa_count, "bn_batches": 0}
    if swa_state and swa_count >= 2:
        ema.module.load_state_dict(cast_like(swa_state, ema.module.state_dict()))
        swa_info["bn_batches"] = recalibrate_batchnorm(ema.module, train_loader, device, args.bn_recalibration_batches)
        logits, _ = predict_head_logits(ema.module, val_loader, device, "main")
        swa_info["val_balanced_main"] = balanced_accuracy_np(logits.argmax(axis=1), val_labels)
        print(f"[{key}] SWA over epochs {swa_epochs}: val balanced (7 classes) {swa_info['val_balanced_main']:.4f}, "
              f"BatchNorm recalibrated on {swa_info['bn_batches']} batches")
        store({k: v.cpu() for k, v in ema.module.state_dict().items()}, "swa", {"swa": swa_info, "history": history})
    partial_path.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
    del model, ema
    if cuda:
        torch.cuda.empty_cache()
    return {"recipe": recipe, "best": best, "history": history, "swa": swa_info}


def save_multitask_checkpoint(path: Path, weights: dict, spec: dict, recipe: dict, variant: str, extra: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {k: v.contiguous() for k, v in weights.items()},
            "classes": CLASSES,
            "triangle_classes": list(TRIANGLE),
            "melanocytic_classes": list(MELANOCYTIC),
            "backbone": spec["backbone"],
            "multitask": True,
            "imgsz": recipe["imgsz"],
            "tri_imgsz": recipe["tri_imgsz"],
            "split": "lesion_grouped_v4_isic_archive",
            "recipe": recipe,
            "model_key": spec["key"],
            "variant": variant,
            **extra,
        },
        path,
    )
    print(f"Saved {path.name}  ({variant}, multi-task)")


def export_backend_checkpoint(source: Path, target: Path) -> None:
    """Plain 7-class checkpoint of the specialist, in the format backend/main.py already loads."""
    import timm
    import torch

    payload = torch.load(source, map_location="cpu", weights_only=False)
    model = timm.create_model(payload["backbone"], pretrained=False, num_classes=len(CLASSES))
    state = {k[len("backbone."):]: v for k, v in payload["model_state_dict"].items() if k.startswith("backbone.")}
    head = {k[len("head_main."):]: v for k, v in payload["model_state_dict"].items() if k.startswith("head_main.")}
    classifier = model.default_cfg.get("classifier", "classifier")
    for suffix, value in head.items():
        state[f"{classifier}.{suffix}"] = value
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or [m for m in missing if not m.startswith("head_")]:
        raise RuntimeError(f"Cannot export a plain checkpoint: missing {missing}, unexpected {unexpected}")
    torch.save(
        {"model_state_dict": model.state_dict(), "classes": CLASSES, "backbone": payload["backbone"],
         "imgsz": payload["imgsz"], "split": payload["split"], "recipe": payload["recipe"],
         "note": "7-class head of the run 7 multi-task specialist, for the existing ensemble backend"},
        target,
    )
    print(f"Saved {target.name} (plain 7-class export of {source.name})")


# --------------------------------------------------------------------------
# Inference with caching
# --------------------------------------------------------------------------


def load_checkpoint_model(path: Path):
    import timm
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = timm.create_model(checkpoint["backbone"], pretrained=False, num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if list(checkpoint["classes"]) != CLASSES:
        raise RuntimeError(f"{path.name}: unexpected class order {checkpoint['classes']}")
    return model, checkpoint


def cached_logits(name: str, path: Path, data_dir: Path, split: str, cache_dir: Path, args, device: str,
                  hflip: bool = False):
    """(logits, labels) for a checkpoint on a split, cached on disk."""
    import numpy as np
    import torch
    from torchvision import datasets

    stat = path.stat()
    tag = hashlib.sha1(
        f"{path.name}|{stat.st_size}|{int(stat.st_mtime)}|{split}|{data_dir.name}|hflip={hflip}".encode()
    ).hexdigest()[:12]
    cache = cache_dir / f"{name.replace('@', '_')}_{split}_{tag}.npz"
    if cache.exists():
        data = np.load(cache)
        return data["logits"], data["labels"]
    model, checkpoint = load_checkpoint_model(path)
    dataset = datasets.ImageFolder(data_dir / split, transform=eval_transform(checkpoint.get("imgsz", 224)))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=args.workers, pin_memory=True)
    model = model.to(device)
    if device.startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    logits, labels = predict_logits(model, loader, device, hflip)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, logits=logits, labels=labels)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return logits, labels


def cached_multitask_logits(name: str, path: Path, head: str, data_dir: Path, imgsz: int, split: str,
                            cache_dir: Path, args, device: str, hflip: bool = False):
    """(logits, labels) of one head of the multi-task specialist on one split, cached on disk."""
    import numpy as np
    import torch
    from torchvision import datasets

    stat = path.stat()
    tag = hashlib.sha1(
        f"{path.name}|{stat.st_size}|{int(stat.st_mtime)}|{head}|{imgsz}|{split}|{data_dir.name}|hflip={hflip}".encode()
    ).hexdigest()[:12]
    cache = cache_dir / f"{name.replace('@', '_')}_{head}_{split}_{tag}.npz"
    if cache.exists():
        data = np.load(cache)
        return data["logits"], data["labels"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if list(checkpoint["classes"]) != CLASSES:
        raise RuntimeError(f"{path.name}: unexpected class order {checkpoint['classes']}")
    spec = {"key": checkpoint["model_key"], "backbone": checkpoint["backbone"], "seed": checkpoint["recipe"]["seed"]}
    model = make_multitask_model(spec, checkpoint["recipe"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.eval().to(device)
    if device.startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    dataset = datasets.ImageFolder(data_dir / split, transform=eval_transform(imgsz))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=args.workers,
                                         pin_memory=True)
    logits, labels = predict_head_logits(model, loader, device, head, hflip)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, logits=logits, labels=labels)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return logits, labels


def refine_group(probs, group: list[int], group_probs, weight: float):
    """Blend the decision inside one group of classes, keeping the group's total probability mass.

    Routing therefore never changes: a photo the pair sent to the triangle stays in the triangle,
    which is what makes the keratinocyte head unable to touch any melanoma decision."""
    import numpy as np

    out = probs.copy()
    if weight <= 0:
        return out
    routed = np.isin(out.argmax(axis=1), group)
    if not routed.any():
        return out
    sub = out[np.ix_(routed, group)]
    total = sub.sum(axis=1, keepdims=True)
    conditional = sub / np.clip(total, 1e-12, None)
    blended = (1 - weight) * conditional + weight * group_probs[routed]
    out[np.ix_(routed, group)] = blended * total
    return out


def apply_prior(probs, shift, tau: float):
    """Parameter-free label-shift correction, scaled by one knob fitted on clean val."""
    import numpy as np

    if tau == 0:
        return probs.copy()
    return softmax(np.log(np.clip(probs, 1e-12, 1.0)) + tau * np.asarray(shift).reshape(1, -1))


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def softmax(logits, temperature: float = 1.0):
    import numpy as np

    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------
# Combination selection (clean validation only)
# --------------------------------------------------------------------------


def selection_score(probs, labels) -> dict:
    """Accuracy and balanced accuracy, plus the mean of both - the target asks for both >= 80%."""
    preds = probs.argmax(axis=1)
    accuracy = float((preds == labels).mean())
    balanced = balanced_accuracy_np(preds, labels)
    return {"accuracy": accuracy, "balanced_accuracy": balanced, "score": 0.5 * (accuracy + balanced)}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def isic_pauc(y_true, scores, min_tpr: float) -> float:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    max_fpr = abs(1 - min_tpr)
    scaled = roc_auc_score(np.abs(np.asarray(y_true) - 1), -1.0 * np.asarray(scores), max_fpr=max_fpr)
    return float(0.5 * max_fpr**2 + (max_fpr - 0.5 * max_fpr**2) / (1.0 - 0.5) * (scaled - 0.5))


def bootstrap_ci(metric_fn, y_true, scores, n_boot: int, rng) -> list[float] | None:
    import numpy as np

    y_true, scores = np.asarray(y_true), np.asarray(scores)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() != y_true[idx].max():
            values.append(metric_fn(y_true[idx], scores[idx]))
    if len(values) < n_boot * 0.5:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def wilson_ci(successes: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z, p = 1.96, successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def threshold_for_sensitivity(y_true, scores, target: float) -> float:
    import numpy as np

    positives = np.sort(np.asarray(scores)[np.asarray(y_true) == 1])[::-1]
    if len(positives) == 0:
        return 0.5
    return float(positives[max(int(np.ceil(target * len(positives))) - 1, 0)])


def operating_point(y_true, predicted_positive, prevalences: list[float]) -> dict:
    import numpy as np

    y_true = np.asarray(y_true).astype(bool)
    pred = np.asarray(predicted_positive).astype(bool)
    tp, fn = int((y_true & pred).sum()), int((y_true & ~pred).sum())
    fp, tn = int((~y_true & pred).sum()), int((~y_true & ~pred).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "sensitivity": sens, "sensitivity_ci95": wilson_ci(tp, tp + fn),
        "specificity": spec, "specificity_ci95": wilson_ci(tn, tn + fp),
        "false_alarms_per_100_benign": round(100 * (1 - spec), 1) if tn + fp else None,
        "benign_flagged_per_detected_cancer_at_prevalence": {
            f"{p:g}": round((1 - spec) * (1 - p) / (sens * p), 2) for p in prevalences if sens > 0
        },
    }


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    import numpy as np

    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    ece = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def task_arrays(probs, labels, task: str):
    import numpy as np

    idx = [CLASSES.index(c) for c in BINARY_TASKS[task]]
    return np.isin(labels, idx).astype(int), probs[:, idx].sum(axis=1), np.isin(probs.argmax(axis=1), idx)


def per_class_metrics(probs, labels) -> dict:
    import numpy as np
    from sklearn.metrics import confusion_matrix, roc_auc_score

    preds = probs.argmax(axis=1)
    matrix = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp, support, predicted = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        recall = tp / support if support else None
        precision = tp / predicted if predicted else None
        f1 = 2 * recall * precision / (recall + precision) if recall and precision else 0.0 if support else None
        positives = labels == i
        per_class[name] = {
            "support": support,
            "recall": recall, "recall_ci95": wilson_ci(tp, support),
            "precision": precision, "precision_ci95": wilson_ci(tp, predicted),
            "f1": f1,
            "auroc_one_vs_rest": float(roc_auc_score(positives, probs[:, i])) if 0 < positives.sum() < len(labels) else None,
        }
    confusions = [
        {
            "true": CLASSES[i], "predicted": CLASSES[j], "count": int(matrix[i, j]),
            "share_of_true_class": float(matrix[i, j] / matrix[i].sum()),
        }
        for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and matrix[i, j] > 0
    ]
    row_sums = matrix.sum(axis=1, keepdims=True)
    return {
        "per_class": per_class,
        "top_confusions": sorted(confusions, key=lambda c: -c["count"])[:12],
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_row_normalised": np.round(matrix / np.maximum(row_sums, 1), 4).tolist(),
    }


def argmax_metrics(probs, labels) -> dict:
    from sklearn.metrics import f1_score

    preds = probs.argmax(axis=1)
    mel, nev = CLASSES.index("melanoma"), CLASSES.index("melanocytic_nevus")
    present = sorted(set(labels.tolist()))
    n_mel, n_nev = int((labels == mel).sum()), int((labels == nev).sum())
    mel_hits = int(((labels == mel) & (preds == mel)).sum())
    return {
        "n": int(len(labels)),
        "accuracy": float((preds == labels).mean()),
        "accuracy_ci95": wilson_ci(int((preds == labels).sum()), len(labels)),
        "balanced_accuracy": balanced_accuracy_np(preds, labels),
        "macro_f1": float(f1_score(labels, preds, labels=present, average="macro", zero_division=0)),
        "melanoma_recall": mel_hits / n_mel if n_mel else None,
        "melanoma_recall_ci95": wilson_ci(mel_hits, n_mel),
        "mel_to_nev": f"{int(((labels == mel) & (preds == nev)).sum())}/{n_mel}",
        "nev_to_mel": f"{int(((labels == nev) & (preds == mel)).sum())}/{n_nev}",
    }


def uncertainty_flag_metrics(probs, labels, args) -> dict:
    import numpy as np

    sorted_probs = np.sort(probs, axis=1)
    flagged = (sorted_probs[:, -1] < args.uncertainty_threshold) | (
        sorted_probs[:, -1] - sorted_probs[:, -2] < args.margin_threshold
    )
    correct = probs.argmax(axis=1) == labels
    malignant = [CLASSES.index(c) for c in BINARY_TASKS["malignant"]]
    missed = np.isin(labels, malignant) & ~np.isin(probs.argmax(axis=1), malignant)
    return {
        "flag_rate": float(flagged.mean()),
        "accuracy_unflagged": float(correct[~flagged].mean()) if (~flagged).any() else None,
        "accuracy_flagged": float(correct[flagged].mean()) if flagged.any() else None,
        "missed_cancers_total": int(missed.sum()),
        "missed_cancers_flagged": int((missed & flagged).sum()),
    }


def binary_metrics(probs, labels, task: str, thresholds: dict[float, float], args, rng) -> dict:
    from sklearn.metrics import roc_auc_score

    prevalences = [float(p) for p in args.prevalences.split(",") if p.strip()]
    y, s, argmax_positive = task_arrays(probs, labels, task)
    result: dict = {
        "n_positive": int(y.sum()),
        "n_negative": int(len(y) - y.sum()),
        "current_rule_argmax": operating_point(y, argmax_positive, prevalences),
    }
    if y.min() == y.max():
        result["note"] = "only one class present"
        return result
    pauc = lambda yy, ss: isic_pauc(yy, ss, args.min_tpr)  # noqa: E731
    result.update(
        {
            "auroc": float(roc_auc_score(y, s)),
            "auroc_ci95": bootstrap_ci(roc_auc_score, y, s, args.bootstrap, rng),
            "pauc": pauc(y, s),
            "pauc_max": 1 - args.min_tpr,
            "pauc_ci95": bootstrap_ci(pauc, y, s, args.bootstrap, rng),
            "operating_points_val_thresholds": {
                f"{t:g}": {"threshold": thr, **operating_point(y, s >= thr, prevalences)}
                for t, thr in thresholds.items()
            },
        }
    )
    return result


def sensitivity_thresholds(probs_val, labels_val, args) -> dict:
    targets = [float(t) for t in args.target_sensitivities.split(",") if t.strip()]
    return {
        task: {t: threshold_for_sensitivity(*task_arrays(probs_val, labels_val, task)[:2], t) for t in targets}
        for task in BINARY_TASKS
    }


def evaluate(probs, labels, thresholds, args, rng, detailed: bool = True) -> dict:
    result = {
        "argmax": argmax_metrics(probs, labels),
        "binary": {task: binary_metrics(probs, labels, task, thresholds[task], args, rng) for task in BINARY_TASKS},
        "ece_top1": expected_calibration_error(probs, labels),
        "uncertainty_flag": uncertainty_flag_metrics(probs, labels, args),
    }
    if detailed:
        result["classes"] = per_class_metrics(probs, labels)
    return result


# --------------------------------------------------------------------------
# Paired comparisons (same images, same bootstrap resamples)
# --------------------------------------------------------------------------


def _rate(preds, labels, true_class: str, predicted_class: str) -> float:
    t, p = CLASSES.index(true_class), CLASSES.index(predicted_class)
    mask = labels == t
    return float((preds[mask] == p).mean()) if mask.any() else float("nan")


def _task_auroc(task: str):
    from sklearn.metrics import roc_auc_score

    def metric(probs, labels, preds):
        y, s, _ = task_arrays(probs, labels, task)
        return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")

    return metric


PAIRED_METRICS = {
    "accuracy": lambda p, y, d: float((d == y).mean()),
    "balanced_accuracy": lambda p, y, d: balanced_accuracy_np(d, y),
    "malignant_auroc": _task_auroc("malignant"),
    "melanoma_auroc": _task_auroc("melanoma"),
    "melanoma_recall": lambda p, y, d: _rate(d, y, "melanoma", "melanoma"),
    "mel_to_nev_rate": lambda p, y, d: _rate(d, y, "melanoma", "melanocytic_nevus"),
    "nev_to_mel_rate": lambda p, y, d: _rate(d, y, "melanocytic_nevus", "melanoma"),
}
LOWER_IS_BETTER = {"mel_to_nev_rate", "nev_to_mel_rate"}
KEY_METRICS = ("malignant_auroc", "balanced_accuracy", "melanoma_recall", "mel_to_nev_rate", "nev_to_mel_rate")


def paired_bootstrap(probs_a, probs_b, labels, args, rng) -> dict:
    """A minus B for every metric in PAIRED_METRICS, with 95% CI and a two-sided bootstrap p-value."""
    import numpy as np

    preds_a, preds_b = probs_a.argmax(axis=1), probs_b.argmax(axis=1)
    diffs: dict[str, list[float]] = {name: [] for name in PAIRED_METRICS}
    for _ in range(args.bootstrap):
        idx = rng.integers(0, len(labels), len(labels))
        for name, fn in PAIRED_METRICS.items():
            a = fn(probs_a[idx], labels[idx], preds_a[idx])
            b = fn(probs_b[idx], labels[idx], preds_b[idx])
            if not (math.isnan(a) or math.isnan(b)):
                diffs[name].append(a - b)
    out = {}
    for name, fn in PAIRED_METRICS.items():
        point = fn(probs_a, labels, preds_a) - fn(probs_b, labels, preds_b)
        values = np.array(diffs[name])
        if len(values) < args.bootstrap * 0.5 or math.isnan(point):
            out[name] = {"a_minus_b": point, "ci95": None, "p_value": None}
            continue
        low, high = np.percentile(values, [2.5, 97.5])
        p_value = float(min(1.0, 2 * min((values <= 0).mean(), (values >= 0).mean())))
        out[name] = {"a_minus_b": float(point), "ci95": [float(low), float(high)], "p_value": p_value}
    return out


def mcnemar(hit_a, hit_b) -> dict:
    from scipy.stats import binomtest

    only_a, only_b = int((hit_a & ~hit_b).sum()), int((~hit_a & hit_b).sum())
    n = only_a + only_b
    return {
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "p_value_exact": float(binomtest(min(only_a, only_b), n, 0.5).pvalue) if n else 1.0,
    }


def mcnemar_report(probs_a, probs_b, labels) -> dict:
    hit_a, hit_b = probs_a.argmax(axis=1) == labels, probs_b.argmax(axis=1) == labels
    report = {"overall": mcnemar(hit_a, hit_b)}
    for i, name in enumerate(CLASSES):
        mask = labels == i
        if mask.any():
            report[name] = mcnemar(hit_a[mask], hit_b[mask])
    return report


def significant(diff: dict) -> str:
    """Direction of a paired difference whose CI excludes zero. For *_rate metrics lower is better."""
    ci = diff.get("ci95")
    if not ci:
        return "n/a"
    if ci[0] > 0:
        return "A higher"
    if ci[1] < 0:
        return "A lower"
    return "no significant difference"


def gains_and_losses(diff: dict) -> tuple[list[str], list[str]]:
    gains, losses = [], []
    for metric in KEY_METRICS:
        direction = significant(diff[metric])
        better, worse = ("A lower", "A higher") if metric in LOWER_IS_BETTER else ("A higher", "A lower")
        if direction == better:
            gains.append(metric)
        elif direction == worse:
            losses.append(metric)
    return gains, losses


def verdict(diff: dict, a: str, b: str) -> str:
    gains, losses = gains_and_losses(diff)
    if gains and not losses:
        return f"{a} BETTER than {b}: significant on {', '.join(gains)}, no significant loss"
    if losses and not gains:
        return f"{a} WORSE than {b}: significant on {', '.join(losses)}"
    if gains and losses:
        return f"MIXED: {a} better on {', '.join(gains)}, worse on {', '.join(losses)}"
    return f"no significant difference between {a} and {b} on {', '.join(KEY_METRICS)}"


# --------------------------------------------------------------------------
# Latency
# --------------------------------------------------------------------------


# Memory is measured in a fresh interpreter, one per combination: RSS deltas inside this
# process are meaningless once torch, the dataset and the caches are already resident.
MEMORY_PROBE = r"""
import json, sys
import psutil, timm, torch

paths, threads = json.loads(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(threads)
rss = lambda: psutil.Process().memory_info().rss / 1e6
baseline = rss()
models, imgsz = [], 224
for path in paths:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = timm.create_model(checkpoint["backbone"], pretrained=False, num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    models.append(model)
    imgsz = max(imgsz, checkpoint.get("imgsz", 224))
    del checkpoint
loaded = rss()
peak = loaded
with torch.no_grad():
    x = torch.randn(1, 3, imgsz, imgsz)
    for _ in range(2):
        for model in models:
            model(x)
            peak = max(peak, rss())
print(json.dumps({"imports_mb": round(baseline, 1), "loaded_mb": round(loaded, 1), "peak_mb": round(peak, 1)}))
"""


def measure_memory(paths: list[Path], threads: int) -> dict | None:
    """Peak RSS of a fresh process holding these checkpoints and running one crop through each."""
    try:
        completed = subprocess.run(
            [sys.executable, "-c", MEMORY_PROBE, json.dumps([str(p) for p in paths]), str(threads)],
            capture_output=True, text=True, timeout=900, check=True,
        )
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception as exc:  # informative only
        print(f"Memory probe failed for {', '.join(p.name for p in paths)}: {exc}")
        return None


def cpu_latency(path: Path, threads: int) -> dict:
    import statistics

    import torch

    model, checkpoint = load_checkpoint_model(path)
    imgsz = checkpoint.get("imgsz", 224)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.no_grad():
            x = torch.randn(1, 3, imgsz, imgsz)
            for _ in range(3):
                model(x)
            samples = []
            for _ in range(10):
                started = time.perf_counter()
                model(x)
                samples.append((time.perf_counter() - started) * 1000)
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "imgsz": imgsz,
        "single_crop_ms": round(statistics.median(samples), 1),
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "checkpoint_mb": round(path.stat().st_size / 1e6, 1),
        "cpu_threads": threads,
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""


def print_table(title: str, rows: dict[str, dict | None]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'variant':26} {'n':>5} {'acc':>6} {'balacc':>6} {'macroF1':>7} {'melRec':>6} {'mel>nev':>8} "
        f"{'nev>mel':>8} {'malAUC':>6} {'melAUC':>6} {'ECE':>5} {'flag%':>5} {'missFlag':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, r in rows.items():
        if r is None:
            print(f"{name:26} (no images in this subset)")
            continue
        a, b, u = r["argmax"], r["binary"], r["uncertainty_flag"]
        print(
            f"{name:26} {a['n']:>5} {fmt(a['accuracy']):>6} {fmt(a['balanced_accuracy']):>6} {fmt(a['macro_f1']):>7} "
            f"{fmt(a['melanoma_recall']):>6} {a['mel_to_nev']:>8} {a['nev_to_mel']:>8} "
            f"{fmt(b['malignant'].get('auroc')):>6} {fmt(b['melanoma'].get('auroc')):>6} {fmt(r['ece_top1'], 2):>5} "
            f"{u['flag_rate'] * 100:>5.0f} {str(u['missed_cancers_flagged']) + '/' + str(u['missed_cancers_total']):>8}"
        )


def print_model_detail(name: str, result: dict) -> None:
    print(f"\n--- {name}: per class ---")
    print(f"{'class':24} {'n':>4} {'recall':>6} {'95% CI':>16} {'precision':>9} {'F1':>5} {'AUROC':>6}")
    for cls, m in result["classes"]["per_class"].items():
        print(
            f"{cls:24} {m['support']:>4} {fmt(m['recall']):>6} {fmt_ci(m['recall_ci95']):>16} "
            f"{fmt(m['precision']):>9} {fmt(m['f1'], 2):>5} {fmt(m['auroc_one_vs_rest']):>6}"
        )
    print("top confusions: " + "; ".join(
        f"{c['true']}->{c['predicted']} {c['count']} ({c['share_of_true_class']:.0%})"
        for c in result["classes"]["top_confusions"][:6]
    ))
    for task, m in result["binary"].items():
        if "auroc" not in m:
            continue
        ops = "; ".join(
            f"sens {t}: {op['sensitivity']:.3f}/spec {op['specificity']:.3f}"
            for t, op in m["operating_points_val_thresholds"].items()
        )
        print(f"[{task}] AUROC {m['auroc']:.3f} {fmt_ci(m['auroc_ci95'])} pAUC {m['pauc']:.3f} | {ops}")


def print_paired(title: str, diff: dict) -> None:
    print(f"\n{title}")
    for name, d in diff.items():
        direction = " (lower is better)" if name in LOWER_IS_BETTER else ""
        print(
            f"  {name:20} {fmt(d['a_minus_b'], 4):>8} {fmt_ci(d['ci95']):>20} p={fmt(d['p_value'], 3)} "
            f"-> {significant(d)}{direction}"
        )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    on_colab = mount_drive_if_colab(args)
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "lesion_grouped_v4_cls"
    highres_dir = Path(args.highres_dir).resolve() if args.highres_dir else workdir / "lesion_grouped_v7_hi"
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else workdir / "raw"
    drive_root = Path(args.drive_root)
    export_dir = Path(args.export_dir) if args.export_dir else drive_root / "export_v7"
    run6_dir = Path(args.run6_dir) if args.run6_dir else drive_root / "export_v6"
    run5_dir = Path(args.run5_dir) if args.run5_dir else drive_root / "export_v5"
    run4_dir = Path(args.run4_dir) if args.run4_dir else drive_root / "export_v4"
    run3_dir = Path(args.run3_dir) if args.run3_dir else drive_root / "export_v3"
    archive_tar = Path(args.archive_tar) if args.archive_tar else drive_root / "isic_archive_448.tar"
    export_dir.mkdir(parents=True, exist_ok=True)
    if on_colab:
        warn_if_not_on_drive(export_dir.resolve(), "--export-dir (checkpoints, results)")
    if args.resize_to < int(args.imgsz * 1.14):
        print(f"WARNING: --resize-to {args.resize_to} is below the eval resize {int(args.imgsz * 1.14)}; images get upscaled.")

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    import numpy as np
    import pandas as pd
    import torch

    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}; data workers: {args.workers}")

    # ---- Existing data and the run 1-3 split ----
    ensure_raw_datasets(raw_dir, args.skip_download)
    ham = collect_ham10000(raw_dir / "ham10000")
    isic = collect_isic2019(raw_dir / "isic2019")
    pad = collect_pad_ufes20(raw_dir / "pad_ufes20")
    samples = dedupe_samples(ham + isic + pad)
    lookup = build_group_lookup(ham, isic, pad)
    patient_by_stem = {s.path.stem: f"pad_patient:{s.patient_id}" for s in pad if s.patient_id}
    print(f"HAM10000: {len(ham)}, ISIC 2019: {len(isic)}, PAD-UFES-20: {len(pad)}, deduped: {len(samples)}")

    run1_membership, _ = assign_splits(
        samples, lookup, RUN1_SPLIT["seed"], RUN1_SPLIT["max_val"], RUN1_SPLIT["max_test"], RUN1_SPLIT["train_cap"]
    )
    membership, manifest = assign_splits(
        samples, lookup, RUN1_SPLIT["seed"], RUN1_SPLIT["max_val"], RUN1_SPLIT["max_test"], None
    )
    for split in ("val", "test"):
        run1_keys = {k for k, v in run1_membership.items() if v == split}
        new_keys = {k for k, v in membership.items() if v == split}
        if run1_keys != new_keys:
            raise RuntimeError(f"{split} selection differs from runs 1-3 ({len(run1_keys ^ new_keys)} images).")
    print("Val/test identical to runs 1-3.")

    # ---- ISIC Archive photos (train only) ----
    manifest_dir = locate_manifest(args, workdir)
    new_manifest = pd.read_csv(manifest_dir / MANIFEST_FILES[0])
    current_manifest = pd.read_csv(manifest_dir / MANIFEST_FILES[1])
    archive_dir = raw_dir / "isic_archive_448"
    available = ensure_archive_photos(new_manifest, archive_dir, archive_tar, args)
    added, archive_report = add_archive_samples(
        samples, membership, lookup, new_manifest, current_manifest, archive_dir, available
    )
    all_samples = samples + added
    print(f"ISIC Archive: {json.dumps(archive_report, indent=2)}")
    for class_name in APP_CLASSES:
        manifest[class_name]["archive_images_added"] = archive_report["added_per_class"].get(class_name, 0)
        manifest[class_name]["train_images_total"] = sum(
            1 for s in all_samples if s.class_name == class_name and membership.get(s.key) == "train"
        )
    print(json.dumps(manifest, indent=2))

    signature = membership_signature(membership, all_samples, args.resize_to)
    signature_file = data_dir / "split_signature.txt"
    if signature_file.exists() and signature_file.read_text(encoding="utf-8").strip() == signature:
        print(f"Dataset present at {data_dir} with a matching split signature, reusing it.")
    else:
        write_dataset(all_samples, membership, manifest, data_dir, signature, args)

    items = {split: split_items(data_dir, split) for split in ("train", "val", "test")}
    written = {split: len(items[split]) for split in items}
    expected = {split: sum(1 for v in membership.values() if v == split) for split in ("train", "val", "test")}
    if written != expected:
        raise RuntimeError(f"Written dataset {written} does not match the split {expected}; delete {data_dir}.")

    # ---- Leakage guard ----
    excluded, leakage_report = run_leakage_guard(items, data_dir, lookup, patient_by_stem, args, rng)
    leakage_report["isic_archive"] = archive_report
    (export_dir / "leakage_audit.json").write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")

    # Photos added from the archive, for the thesis citations (license + attribution per photo).
    added_ids = {s.path.stem for s in added}
    new_manifest[new_manifest["isic_id"].isin(added_ids)][
        ["isic_id", "class", "license", "attribution", "diagnosis_confirm_type"]
    ].to_csv(export_dir / "training_archive_photos.csv", index=False)

    # ---- Second dataset at --hi-resize-to for the keratinocyte head ----
    hi_signature = highres_signature(membership, all_samples, args)
    hi_signature_file = highres_dir / "hi_signature.txt"
    if hi_signature_file.exists() and hi_signature_file.read_text(encoding="utf-8").strip() == hi_signature:
        print(f"High-resolution copy present at {highres_dir}, reusing it.")
    else:
        write_highres_dataset(all_samples, membership, highres_dir, TRIANGLE, args)
        hi_signature_file.write_text(hi_signature, encoding="utf-8")
    # val and test hold every class (the head scores whatever the pair routes to it) and must line
    # up photo by photo with the main dataset; train holds only the specialist classes.
    hi_items = {split: split_items(highres_dir, split) for split in ("val", "test")}
    for split in ("val", "test"):
        if [i for i, _ in hi_items[split]] != [i for i, _ in items[split]]:
            raise RuntimeError(f"The {split} order of the {args.hi_resize_to} px copy differs from the main dataset.")
    hi_train = sum(1 for _ in (highres_dir / "train").glob("*/*.jpg"))
    print(f"{args.hi_resize_to} px copy: train {hi_train} photos of {', '.join(TRIANGLE)}, "
          f"val {len(hi_items['val'])}, test {len(hi_items['test'])}")

    # ---- Training: only the multi-task specialist; ConvNeXt-Small comes from run 6 ----
    generalist_path = export_dir / GENERALIST["run6_file"]
    if not generalist_path.exists():
        source = run6_dir / GENERALIST["run6_file"]
        if not source.exists():
            raise FileNotFoundError(
                f"The run 6 generalist {source} is missing; pass --run6-dir or copy {GENERALIST['run6_file']} there."
            )
        shutil.copyfile(source, generalist_path)
        print(f"Reused the run 6 generalist: {source} -> {generalist_path.name}")
    training: dict = {}
    if variant_path(export_dir, SPECIALIST["key"], "best").exists() and not args.retrain:
        print(f"Checkpoint exists, skipping training: best_{SPECIALIST['key']}_run7.pt")
    else:
        training[SPECIALIST["key"]] = train_multitask(
            SPECIALIST, data_dir, highres_dir, export_dir, items, hi_items, excluded, lookup, args, device
        )

    # ---- Logits: the generalist, every specialist variant, and runs 6/5/4 for reference ----
    cache_dir = export_dir / "logits_cache"
    probs: dict[str, dict] = {}
    heads: dict[str, dict] = {}
    labels_by_split: dict[str, object] = {}

    def remember(split: str, labels) -> None:
        if split in labels_by_split and not np.array_equal(labels, labels_by_split[split]):
            raise RuntimeError(f"Label order differs on {split}.")
        labels_by_split[split] = labels

    for name, path in {"cn42": generalist_path}.items():
        probs[name] = {}
        for split in ("val", "test"):
            logits, labels = cached_logits(name, path, data_dir, split, cache_dir, args, device)
            remember(split, labels)
            probs[name][split] = softmax(logits)
            if not args.no_tta:
                flipped, _ = cached_logits(name, path, data_dir, split, cache_dir, args, device, hflip=True)
                probs.setdefault(f"{name}@tta", {})[split] = softmax(flipped)

    specialist_variants = [v for v in CHECKPOINT_VARIANTS if variant_path(export_dir, SPECIALIST["key"], v).exists()]
    if not specialist_variants:
        raise RuntimeError("No specialist checkpoint was produced.")
    for variant in specialist_variants:
        path = variant_path(export_dir, SPECIALIST["key"], variant)
        name = f"b3mt@{variant}"
        probs[name], heads[name] = {}, {}
        for split in ("val", "test"):
            main_logits, labels = cached_multitask_logits(name, path, "main", data_dir, args.imgsz, split,
                                                          cache_dir, args, device)
            remember(split, labels)
            probs[name][split] = softmax(main_logits)
            mel_logits, _ = cached_multitask_logits(name, path, "mel", data_dir, args.imgsz, split,
                                                    cache_dir, args, device)
            tri_logits, _ = cached_multitask_logits(name, path, "tri", highres_dir, args.tri_imgsz, split,
                                                    cache_dir, args, device)
            heads[name][split] = {"mel": softmax(mel_logits), "tri": softmax(tri_logits)}
            if not args.no_tta and variant == specialist_variants[0]:
                flipped, _ = cached_multitask_logits(name, path, "main", data_dir, args.imgsz, split,
                                                     cache_dir, args, device, hflip=True)
                probs.setdefault(f"{name}@tta", {})[split] = softmax(flipped)

    reference_sources = {
        "run6_cn42": (run6_dir, "best_cn42_run6.pt"),
        "run6_b3": (run6_dir, "best_b3_run6.pt"),
        "run5_convnext_s": (run5_dir, "best_convnext_small_run5.pt"),
        "run4_b3": (run4_dir, "best_efficientnet_b3_isic_archive_v4.pt"),
        "run4_convnext": (run4_dir, "best_convnext_tiny_isic_archive_v4.pt"),
    }
    for name, (folder, filename) in reference_sources.items():
        path = folder / filename
        if not path.exists():
            print(f"WARNING: {path} not found; skipping that reference.")
            continue
        probs[name] = {}
        for split in ("val", "test"):
            logits, labels = cached_logits(name, path, data_dir, split, cache_dir, args, device)
            remember(split, labels)
            probs[name][split] = softmax(logits)

    ids = {split: [i for i, _ in items[split]] for split in ("val", "test")}
    val_clean = np.array([i not in excluded["val"] for i in ids["val"]])
    test_clean = np.array([i not in excluded["test"] for i in ids["test"]])
    test_all = np.ones(len(ids["test"]), dtype=bool)
    smartphone = np.array([stem_of(i).startswith(SMARTPHONE_PREFIX) for i in ids["test"]])
    archive_lesion_known = set(current_manifest.loc[current_manifest["lesion_id"].notna(), "isic_id"])
    identity_known = np.array([stem_of(i) in archive_lesion_known or stem_of(i).startswith(SMARTPHONE_PREFIX)
                               for i in ids["test"]])
    test_primary = test_clean & identity_known
    y_val, y_test = labels_by_split["val"], labels_by_split["test"]
    y_val_clean = y_val[val_clean]

    # ======================================================================
    # Tuning, on the clean validation set only
    # ======================================================================
    selection: dict = {"knobs": {}}

    def accuracy_of(p) -> float:
        return float((p.argmax(axis=1) == y_val_clean).mean())

    def balanced_of(p) -> float:
        return balanced_accuracy_np(p.argmax(axis=1), y_val_clean)

    def melanoma_recall_of(p) -> float:
        mel = CLASSES.index("melanoma")
        mask = y_val_clean == mel
        return float((p.argmax(axis=1)[mask] == mel).mean()) if mask.any() else float("nan")

    # (a) Which specialist checkpoint, by the same score used during training.
    scored = {v: selection_score(probs[f"b3mt@{v}"]["val"][val_clean], y_val_clean) for v in specialist_variants}
    picked = max(scored, key=lambda v: scored[v]["score"])
    specialist = f"b3mt@{picked}"
    selection["specialist_checkpoint"] = {"picked": picked, "val": scored}
    print(f"\n=== Step (a): specialist checkpoint on clean val ===")
    for v, s in scored.items():
        print(f"  {v:6} acc {s['accuracy']:.3f}  balacc {s['balanced_accuracy']:.3f}{'   <- picked' if v == picked else ''}")

    # (b) Horizontal-flip TTA for the pair, accepted only if it earns --min-val-gain.
    def pair_probs(split: str, tta: bool):
        first = probs[f"cn42@tta"][split] if tta and "cn42@tta" in probs else probs["cn42"][split]
        second = (probs[f"{specialist}@tta"][split] if tta and f"{specialist}@tta" in probs
                  else probs[specialist][split])
        return 0.5 * first + 0.5 * second

    base_plain = pair_probs("val", False)[val_clean]
    use_tta = False
    if not args.no_tta and f"{specialist}@tta" in probs:
        base_tta = pair_probs("val", True)[val_clean]
        gain = accuracy_of(base_tta) - accuracy_of(base_plain)
        use_tta = gain >= args.min_val_gain
        selection["knobs"]["tta"] = {"val_accuracy_gain": gain, "accepted": bool(use_tta)}
        print(f"\n=== Step (b): horizontal-flip TTA, val accuracy {accuracy_of(base_plain):.4f} -> "
              f"{accuracy_of(base_tta):.4f} ({gain:+.4f}) -> {'accepted' if use_tta else 'rejected'} ===")
    base = {split: pair_probs(split, use_tta) for split in ("val", "test")}

    # (c) Blending weights of the two heads, on clean val. The triangle head cannot touch a
    # melanoma decision; the melanocytic one may, so it is constrained to keep its recall.
    tri_idx, mel_idx = class_indices(TRIANGLE), class_indices(MELANOCYTIC)
    head_probs = heads[specialist]
    base_accuracy, base_balanced = accuracy_of(base["val"][val_clean]), balanced_of(base["val"][val_clean])
    base_recall = melanoma_recall_of(base["val"][val_clean])
    weights_grid = [round(w, 3) for w in np.arange(0.0, 1.0 + 1e-9, args.blend_step)]
    chosen = {}
    print(f"\n=== Step (c): blending weights on clean val (base accuracy {base_accuracy:.4f}, "
          f"balanced {base_balanced:.4f}, melanoma recall {base_recall:.3f}) ===")
    current = {split: base[split].copy() for split in ("val", "test")}
    for task, group in (("tri", tri_idx), ("mel", mel_idx)):
        rows = []
        for weight in weights_grid:
            candidate = refine_group(current["val"], group, head_probs["val"][task], weight)[val_clean]
            rows.append({"weight": weight, "accuracy": accuracy_of(candidate), "balanced": balanced_of(candidate),
                         "melanoma_recall": melanoma_recall_of(candidate)})
        feasible = [r for r in rows
                    if r["accuracy"] - rows[0]["accuracy"] >= args.min_val_gain
                    and r["balanced"] >= rows[0]["balanced"] - args.max_bal_drop
                    and r["melanoma_recall"] >= base_recall - 1e-9]
        best_row = max(feasible, key=lambda r: r["accuracy"]) if feasible else rows[0]
        chosen[task] = best_row["weight"]
        selection["knobs"][f"blend_{task}"] = {"chosen": best_row["weight"], "grid": rows}
        label = SUBTASKS[task]["label"]
        print(f"  {label}: " + "; ".join(f"{r['weight']:.1f}: {r['accuracy']:.4f}" for r in rows))
        print(f"  -> weight {best_row['weight']:.1f}, val accuracy {best_row['accuracy']:.4f}, "
              f"balanced {best_row['balanced']:.4f}, melanoma recall {best_row['melanoma_recall']:.3f}")
        current = {split: refine_group(current[split], group, head_probs[split][task], best_row["weight"])
                   for split in ("val", "test")}

    # (d) Optional class-prior correction, one parameter, same acceptance rule.
    taus = [float(t) for t in args.prior_taus.split(",") if t.strip()]
    prior_shift = np.log(np.clip(np.bincount(y_val_clean, minlength=len(CLASSES)) / len(y_val_clean), 1e-9, None)
                         * len(CLASSES))
    rows = []
    for tau in taus:
        candidate = apply_prior(current["val"], prior_shift, tau)[val_clean]
        rows.append({"tau": tau, "accuracy": accuracy_of(candidate), "balanced": balanced_of(candidate),
                     "melanoma_recall": melanoma_recall_of(candidate)})
    reference_row = rows[0]
    feasible = [r for r in rows
                if r["accuracy"] - reference_row["accuracy"] >= args.min_val_gain
                and r["balanced"] >= reference_row["balanced"] - args.max_bal_drop
                and r["melanoma_recall"] >= base_recall - 1e-9]
    tau = max(feasible, key=lambda r: r["accuracy"])["tau"] if feasible else 0.0
    selection["knobs"]["prior_tau"] = {"chosen": tau, "grid": rows}
    print(f"\n=== Step (d): class-prior correction === " + "; ".join(
        f"tau {r['tau']:.2f}: acc {r['accuracy']:.4f}, bal {r['balanced']:.4f}" for r in rows))
    print(f"  -> tau {tau:.2f}")
    final = {split: apply_prior(current[split], prior_shift, tau) for split in ("val", "test")}
    selection["final"] = {"specialist": specialist, "tta": use_tta, "blend": chosen, "prior_tau": tau,
                          "val_accuracy": accuracy_of(final["val"][val_clean]),
                          "val_balanced_accuracy": balanced_of(final["val"][val_clean])}
    print(f"\nFinal system on clean val: accuracy {selection['final']['val_accuracy']:.4f}, "
          f"balanced {selection['final']['val_balanced_accuracy']:.4f} "
          f"(base pair {base_accuracy:.4f} / {base_balanced:.4f})")

    # ======================================================================
    # Test set: the system, its pieces and the earlier runs
    # ======================================================================
    variants: dict[str, dict] = {
        "run7_full": final,
        "run7_base_pair": base,
        "run7_tri_only": {s: refine_group(base[s], tri_idx, head_probs[s]["tri"], chosen["tri"]) for s in ("val", "test")},
        "run7_mel_only": {s: refine_group(base[s], mel_idx, head_probs[s]["mel"], chosen["mel"]) for s in ("val", "test")},
        "run7_cn42_only": probs["cn42"],
        "run7_b3mt_only": probs[specialist],
    }
    if "run6_b3" in probs:
        variants["run6_cn42+b3"] = {s: 0.5 * probs["run6_cn42"][s] + 0.5 * probs["run6_b3"][s] for s in ("val", "test")}
    if "run4_b3" in probs:
        variants["run4_ens"] = {s: 0.5 * probs["run4_b3"][s] + 0.5 * probs["run4_convnext"][s] for s in ("val", "test")}

    thresholds = {name: sensitivity_thresholds(v["val"][val_clean], y_val_clean, args) for name, v in variants.items()}

    def score(name: str, mask, detailed: bool = True) -> dict | None:
        if not mask.any():
            return None
        return evaluate(variants[name]["test"][mask], y_test[mask], thresholds[name], args, rng, detailed)

    results: dict = {"primary_test": {}, "clean_test": {}, "full_test": {}, "by_modality": {}}
    for name in variants:
        results["primary_test"][name] = score(name, test_primary)
        results["clean_test"][name] = score(name, test_clean, detailed=False)
        results["full_test"][name] = score(name, test_all, detailed=False)
    print(
        f"\nTest photos: {len(y_test)} in split, {int(test_clean.sum())} clean, "
        f"{int(test_primary.sum())} primary (clean and lesion identity known)."
    )
    print_table("PRIMARY test (clean, lesion identity known)", results["primary_test"])
    print_table("Clean test", results["clean_test"])
    print_table("Full test split (same 1421 photos as runs 1-6)", results["full_test"])
    for name in ("run7_full", "run7_base_pair"):
        print_model_detail(name, results["primary_test"][name])

    target = results["primary_test"]["run7_full"]["argmax"]
    print(
        f"\nTARGET (accuracy >= 0.80) on the primary test: accuracy {target['accuracy']:.3f}, "
        f"balanced accuracy {target['balanced_accuracy']:.3f} -> "
        f"{'REACHED' if target['accuracy'] >= 0.80 else 'NOT REACHED'}"
    )

    for name in ("run7_full", "run6_cn42+b3"):
        if name in variants:
            results["by_modality"][name] = {
                "dermoscopy": score(name, test_primary & ~smartphone, detailed=False),
                "smartphone": score(name, test_primary & smartphone, detailed=False),
            }
    print_table("Primary test, dermoscopy", {n: r["dermoscopy"] for n, r in results["by_modality"].items()})
    print_table("Primary test, smartphone (PAD-UFES-20)", {n: r["smartphone"] for n, r in results["by_modality"].items()})

    # What the heads actually did, in photos rather than percentages.
    routing = {}
    base_pred, full_pred = base["test"].argmax(axis=1), final["test"].argmax(axis=1)
    for task, group in (("tri", tri_idx), ("mel", mel_idx)):
        routed = np.isin(base_pred, group) & test_primary
        changed = routed & (base_pred != full_pred)
        fixed = int((changed & (full_pred == y_test)).sum())
        broken = int((changed & (base_pred == y_test)).sum())
        routing[task] = {"routed": int(routed.sum()), "changed": int(changed.sum()), "fixed": fixed,
                         "broken": broken, "net_photos": fixed - broken,
                         "net_accuracy_pp": round((fixed - broken) / max(1, int(test_primary.sum())) * 100, 2)}
        print(f"[{SUBTASKS[task]['label']}] primary test: routed {routing[task]['routed']}, changed "
              f"{routing[task]['changed']}, fixed {fixed}, broken {broken}, net {fixed - broken} photos "
              f"({routing[task]['net_accuracy_pp']:+.2f} pp)")

    decisions: dict = {}

    def compare(key: str, a: str, b: str, mask, title: str) -> None:
        if a not in variants or b not in variants:
            return
        diff = paired_bootstrap(variants[a]["test"][mask], variants[b]["test"][mask], y_test[mask], args, rng)
        decisions[key] = {
            "a": a, "b": b, "n": int(mask.sum()), "difference": diff, "verdict": verdict(diff, a, b),
            "mcnemar": mcnemar_report(variants[a]["test"][mask], variants[b]["test"][mask], y_test[mask]),
        }
        print_paired(f"{title} (n={int(mask.sum())})", diff)
        print(f"VERDICT: {decisions[key]['verdict']}")

    compare("full_vs_base", "run7_full", "run7_base_pair", test_primary,
            "RUN 7 with specialist heads minus the same pair without them, PRIMARY test")
    compare("full_vs_run6_pair", "run7_full", "run6_cn42+b3", test_primary,
            "RUN 7 minus the RUN 6 pair (ConvNeXt-Small + B3), primary test")
    compare("full_vs_run6_pair_full", "run7_full", "run6_cn42+b3", test_all,
            "RUN 7 minus the RUN 6 pair, full test")
    compare("tri_vs_base", "run7_tri_only", "run7_base_pair", test_primary,
            "Keratinocyte head only minus the base pair, primary test")
    compare("mel_vs_base", "run7_mel_only", "run7_base_pair", test_primary,
            "Melanocytic head only minus the base pair, primary test")
    compare("full_vs_run4", "run7_full", "run4_ens", test_primary, "RUN 7 minus the RUN 4 ensemble, primary test")

    # Memorisation check: are excluded or identity-unknown photos easier than primary ones?
    from scipy.stats import fisher_exact

    hits = final["test"].argmax(axis=1) == y_test
    reasons = np.array([excluded["test"].get(i, "") for i in ids["test"]])
    reasons = np.where((reasons == "") & ~identity_known, "lesion_identity_unknown", reasons)
    memorisation = {}
    for reason in sorted(set(reasons) - {""}):
        mask = reasons == reason
        a, b = int(hits[mask].sum()), int((~hits[mask]).sum())
        c, d = int(hits[test_primary].sum()), int((~hits[test_primary]).sum())
        _, p_value = fisher_exact([[a, b], [c, d]], alternative="greater")
        memorisation[reason] = {"n": int(mask.sum()), "accuracy": a / (a + b), "primary_accuracy": c / (c + d),
                                "p_value_more_accurate": float(p_value)}
        print(
            f"[leakage] {reason}: accuracy {a / (a + b):.3f} (n={a + b}) vs primary {c / (c + d):.3f}, "
            f"p(more accurate)={p_value:.3f}{'  <-- possible leakage' if p_value < 0.05 else ''}"
        )
    leakage_report["memorisation_check"] = memorisation
    (export_dir / "leakage_audit.json").write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")

    # ---- CPU cost: the deployed pair, with and without the second forward pass at 448 px ----
    specialist_path = variant_path(export_dir, SPECIALIST["key"], picked)
    backend_copy = export_dir / "best_b3_run7_7class.pt"
    export_backend_checkpoint(specialist_path, backend_copy)
    latency = {}
    for name, path in (("cn42", generalist_path), ("b3mt_7class", backend_copy)):
        try:
            latency[name] = cpu_latency(path, args.cpu_threads)
        except Exception as exc:  # informative only
            print(f"Latency benchmark failed for {name}: {exc}")
    if len(latency) == 2:
        pair_ms = sum(v["single_crop_ms"] for v in latency.values())
        tri_ms = latency["b3mt_7class"]["single_crop_ms"] * (args.tri_imgsz / args.imgsz) ** 2
        latency["pair_single_crop_ms"] = round(pair_ms, 1)
        latency["pair_plus_keratinocyte_head_ms"] = round(pair_ms + tri_ms, 1)
        latency["note"] = ("The keratinocyte head needs a second pass of the specialist at --tri-imgsz, "
                           "and only for crops routed into the triangle (about half of them).")
    memory = measure_memory([generalist_path, backend_copy], args.cpu_threads)
    print(f"\nCPU cost, {args.cpu_threads} threads: {json.dumps(latency)}")
    print(f"RSS of a fresh process holding both models: {json.dumps(memory)}")

    # ---- Outputs ----
    mal = [CLASSES.index(c) for c in BINARY_TASKS["malignant"]]
    mel = CLASSES.index("melanoma")

    def write_predictions(path: Path, split: str, item_ids: list[str], labels, extra_columns: dict) -> None:
        names = list(variants)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "true_class"] + list(extra_columns)
                            + [f"{n}:{col}" for n in names for col in ("pred", "p_malignant", "p_melanoma")]
                            + [f"run7_full:p_{c}" for c in CLASSES])
            for row, item_id in enumerate(item_ids):
                values = [item_id, CLASSES[labels[row]]] + [column[row] for column in extra_columns.values()]
                for n in names:
                    p = variants[n][split][row]
                    values += [CLASSES[int(p.argmax())], round(float(p[mal].sum()), 5), round(float(p[mel]), 5)]
                values += [round(float(v), 5) for v in variants["run7_full"][split][row]]
                writer.writerow(values)

    write_predictions(export_dir / "test_predictions.csv", "test", ids["test"], y_test, {
        "clean": test_clean.astype(int), "identity_known": identity_known.astype(int),
        "primary": test_primary.astype(int), "smartphone": smartphone.astype(int),
        "exclusion_reason": [excluded["test"].get(i, "") for i in ids["test"]],
    })
    write_predictions(export_dir / "val_predictions.csv", "val", ids["val"], y_val, {
        "clean": val_clean.astype(int),
        "exclusion_reason": [excluded["val"].get(i, "") for i in ids["val"]],
    })

    config = {
        "backend_env": {
            "DERMAVISION_CLASSIFICATION_BACKEND": "ensemble",
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS": f"{generalist_path.name},{backend_copy.name}",
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS": "0.5,0.5",
        },
        "imgsz": args.imgsz,
        "specialist_checkpoint": specialist_path.name,
        "refinement": {
            "triangle": {"classes": list(TRIANGLE), "weight": chosen["tri"], "imgsz": args.tri_imgsz},
            "melanocytic": {"classes": list(MELANOCYTIC), "weight": chosen["mel"], "imgsz": args.imgsz},
            "prior_tau": tau, "tta_hflip": use_tta,
            "note": ("The plain ensemble backend reproduces run7_base_pair. The refinement needs the multi-task "
                     "checkpoint and the routing rule: keep the group's probability mass, blend inside the group."),
        },
        "sensitivity_thresholds_val": {t: {f"{k:g}": v for k, v in th.items()}
                                       for t, th in thresholds["run7_full"].items()},
    }
    (export_dir / "run7_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    summary = {
        "data_dir": str(data_dir),
        "highres_dir": str(highres_dir),
        "split_manifest": manifest,
        "isic_archive": archive_report,
        "test_photos": {"split": int(len(y_test)), "clean": int(test_clean.sum()), "primary": int(test_primary.sum()),
                        "smartphone_primary": int((test_primary & smartphone).sum())},
        "val_photos": {"split": int(len(y_val)), "clean": int(val_clean.sum())},
        "leakage_summary": {k: leakage_report[k] for k in ("lesion_group_overlaps", "excluded_counts", "excluded_by_reason")},
        "duplicate_calibration": leakage_report["duplicates"]["calibration"],
        "memorisation_check": memorisation,
        "training": training,
        "selection_on_clean_val": selection,
        "routing_effect_primary_test": routing,
        "decisions": decisions,
        "cpu_latency": latency,
        "memory": memory,
        "results": results,
    }
    (export_dir / "run7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nSaved to {export_dir}:\n  run7_summary.json, run7_config.json, leakage_audit.json,\n"
        f"  test_predictions.csv, val_predictions.csv, best_b3mt_run7*.pt, best_b3_run7_7class.pt"
    )


if __name__ == "__main__":
    main()
