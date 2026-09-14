"""Improve the Stage B ensemble (EfficientNet-B3 + ConvNeXt-Tiny), measure
everything needed to decide between the ensemble and a single model, and
harden the guarantee that no image of a test lesion leaks into training.

Why (TODO.md, 2026-09-14): run 1 of train_lesion_grouped_ensemble_colab.py fixed
the lesion_id leakage, but both models overfit hard (train 99.7% vs val 71%),
the ensemble reached only 72.6% accuracy / malignant AUROC 0.886 / melanoma
recall 0.70 on the clean test, it was strongly underconfident (T = 0.66), and
only the ensemble was scored, so "ensemble or one model" could not be decided.

Changes vs run 1. Several at once on purpose: they all target the same failure
(memorising the few unique training lesions instead of generalising).
 1. More unique lesions: the 3000-per-class train cap is removed (adds mostly
    nevus and melanoma lesions). Val/test are exactly the run-1 selections.
 2. Lesion-level, class-balanced sampling: every epoch draws classes uniformly,
    lesions uniformly within a class and photos uniformly within a lesion, so
    lesions with many photos no longer dominate. Replaces the class-weighted loss.
 3. Augmentation modelled on the SIIM-ISIC 2020 winning solution: all 8 dihedral
    orientations (dermoscopy has no canonical orientation), shift/scale/rotate,
    colour jitter, blur, cutout (random erasing).
 4. Regularisation: AdamW weight decay 0.05 (not on norm/bias), stochastic depth,
    EMA of the weights, 1 warmup epoch + cosine, 15 epochs.
 5. Checkpoint selection on clean-val balanced accuracy (was plain accuracy).
 6. Post-hoc, fitted on the clean val split only: 8x dihedral TTA, per-model
    temperature, ensemble weight, ensemble temperature, sensitivity thresholds.

Leakage guarantee, enforced before any evaluation (the test split is scored once):
 a. every lesion group (HAM10000/ISIC 2019 lesion_id, PAD-UFES-20 lesion_id) is
    in exactly one split -- asserted, the run stops otherwise;
 b. PAD-UFES-20 patients: val/test photos of a patient who has any train photo
    are excluded (patient level, stricter than lesion level);
 c. perceptual-hash near-duplicates in all 8 orientations: val/test photos that
    duplicate a train photo (and test photos duplicating val) are excluded, together
    with the other photos of their lesion. This catches re-encoded / resized /
    flipped copies stored under a different file name without a lesion_id, which
    (a) cannot see;
 d. embedding audit for "same lesion, different photo, no metadata": nearest
    train neighbour cosine similarity (ImageNet ConvNeXt features) against a
    threshold calibrated on known different-lesion pairs (1% false positives).
    Reports how many val/test photos exceed it vs the 1% expected by chance, the
    detector's sensitivity on known same-lesion pairs, and re-scores the headline
    metrics on a strict test subset without the suspicious photos;
 e. temperatures, ensemble weight, thresholds and the "best single model" are
    chosen on val only.
Exclusions only remove images, so the clean test is a subset of run 1's test:
run-1 checkpoints are still leak-free on it and directly comparable.

Measurements for the ensemble vs single model decision:
 - each model (B3, ConvNeXt-Tiny, ensemble), plain and TTA+calibrated: per-class
   precision / recall / F1 with CIs, one-vs-rest AUROC, confusion matrix (counts
   and row-normalised), top confusions, mel->nev / nev->mel, AUROC + pAUC for
   malignant / needs_consultation / melanoma, sensitivity-targeted operating
   points, ECE, uncertainty-flag efficacy, dermoscopy vs smartphone;
 - paired bootstrap (ensemble minus each single model), McNemar tests overall and
   per class, error complementarity (disagreement, oracle accuracy, errors the
   ensemble fixes or introduces);
 - CPU latency per crop and parameter count;
 - printed verdicts: new vs run 1 (and vs production on the fair subset), and
   ensemble vs the best single model (picked on val).

Backend note: checkpoints keep the format backend/main.py loads (same backbone
names and eval preprocessing). TTA and temperatures are NOT in the backend yet;
the plain checkpoints work as-is, the calibrated/TTA numbers need a backend
change (values are written to improved_ensemble_config.json).

Sources: SIIM-ISIC 2020 1st place (augmentations, 15 epochs + warmup, 8x TTA):
https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution
Perez et al. 2018, Data Augmentation for Skin Lesion Analysis (geometric +
colour augmentation, test-time averaging): https://arxiv.org/abs/1809.01442

Expected Colab T4 time: dataset build ~20-35 min (skipped when it exists),
leakage audit ~5-10 min, B3 ~40-60 min, ConvNeXt-Tiny ~50-70 min, evaluation of
all models with TTA ~10-15 min. Resumable: training state is saved every epoch
to --export-dir, finished checkpoints are reused. Keep the export dir on Drive:

    from google.colab import drive
    drive.mount('/content/drive')
    sys.argv = ["train_improved_ensemble_colab.py",
                "--workdir", "/content/dermavision_lesion_grouped",
                "--export-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export_v2",
                "--baseline-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export",
                "--production-dir", "/content/drive/MyDrive/dermavision_cls_repair/export"]
    main()

--baseline-dir: folder with run 1's best_*_lesiongrouped.pt (optional),
--production-dir: folder with production best_efficientnet_b3.pt and
best_convnext_tiny.pt (optional). Without them the comparisons are skipped.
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

BACKBONES = ("efficientnet_b3", "convnext_tiny")
SHORT_NAME = {"efficientnet_b3": "b3", "convnext_tiny": "convnext"}

# Per-backbone settings. lr/batch as in run 1 (both worked); stochastic depth as
# in the ConvNeXt-T and EfficientNet reference recipes.
RECIPES = {
    "efficientnet_b3": {"imgsz": 224, "batch": 64, "lr": 3e-4, "dropout": 0.3, "drop_path": 0.2},
    "convnext_tiny": {"imgsz": 224, "batch": 48, "lr": 1e-4, "dropout": 0.2, "drop_path": 0.1},
}

# Run 1 split: val/test selections must be reproduced exactly.
RUN1_SPLIT = {"seed": 42, "max_val": 300, "max_test": 300, "train_cap": 3000}
# Production split (per image, 2026-08), replayed to find lesions production saw.
PRODUCTION_SPLIT = {"seed": 42, "max_val": 200, "max_test": 200, "train_cap": 3000}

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Improve and fully evaluate the Stage B ensemble.")
    parser.add_argument("--workdir", default="/content/dermavision_lesion_grouped")
    parser.add_argument("--data-dir", default=None, help="Default: <workdir>/lesion_grouped_v2_cls")
    parser.add_argument("--raw-dir", default=None, help="Default: <workdir>/raw (shared with run 1)")
    parser.add_argument("--export-dir", default=None, help="Default: <workdir>/export_v2 (use Drive)")
    parser.add_argument("--baseline-dir", default=None, help="Run 1 checkpoints (best_*_lesiongrouped.pt).")
    parser.add_argument("--production-dir", default=None, help="Production best_efficientnet_b3.pt + best_convnext_tiny.pt.")
    parser.add_argument("--train-cap", type=int, default=0, help="Max train images per class, 0 = no cap.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=14000)
    parser.add_argument("--class-balance-power", type=float, default=1.0,
                        help="1 = classes drawn uniformly, 0 = proportional to their lesion count.")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--imgsz-b3", type=int, default=RECIPES["efficientnet_b3"]["imgsz"])
    parser.add_argument("--imgsz-convnext", type=int, default=RECIPES["convnext_tiny"]["imgsz"])
    parser.add_argument("--retrain", action="store_true", help="Train even if a finished checkpoint exists.")
    parser.add_argument("--resize-to", type=int, default=320)
    parser.add_argument("--phash-max-distance", type=int, default=5,
                        help="Hamming distance (of 64 bits) at or below which two photos count as duplicates.")
    parser.add_argument("--embedding-fpr", type=float, default=0.01)
    parser.add_argument("--embedding-query-sample", type=int, default=3000)
    parser.add_argument("--skip-embedding-audit", action="store_true")
    parser.add_argument("--target-sensitivities", default="0.90,0.95,0.98")
    parser.add_argument("--prevalences", default="0.01,0.05")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.65)
    parser.add_argument("--margin-threshold", type=float, default=0.1)
    parser.add_argument("--min-tpr", type=float, default=0.8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    parser.add_argument("--cpu-threads", type=int, default=2, help="Threads for the CPU latency benchmark.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime arguments: {' '.join(unknown)}")
    return args


def recipe_for(backbone: str, args: argparse.Namespace) -> dict:
    imgsz = args.imgsz_b3 if backbone == "efficientnet_b3" else args.imgsz_convnext
    return {
        **RECIPES[backbone],
        "imgsz": imgsz,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "patience": args.patience,
        "samples_per_epoch": args.samples_per_epoch,
        "class_balance_power": args.class_balance_power,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "ema_decay": args.ema_decay,
        "train_cap": args.train_cap,
    }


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
        "kaggle", "pandas", "tqdm", "numpy",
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
# Sample collection (order and dedupe identical to run 1)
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
        print(
            "WARNING: no ISIC 2019 lesion_id metadata found; ISIC-only images are grouped per image. "
            "The perceptual-hash and embedding checks below still run."
        )
    return lookup


def group_of(stem: str, lookup: dict[str, str]) -> str:
    return lookup.get(stem, f"img:{stem}")


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


def assign_splits(
    samples: list[Sample], lookup: dict[str, str], seed: int, max_val: int, max_test: int, train_cap: int | None
) -> tuple[dict[str, str], dict[str, dict]]:
    """Sample key -> split. Identical to run 1's logic; train_cap=None means no cap.

    Groups are shuffled per class with one RNG; val and test are filled first, so
    the val/test selection does not depend on the train cap.
    """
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
                continue  # over the train cap: unused, never enters any split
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


def replay_production_seen_stems(samples: list[Sample]) -> set[str]:
    """Stems in the production train selection + val, replaying the original per-image split."""
    rng = random.Random(PRODUCTION_SPLIT["seed"])
    seen: set[str] = set()
    for class_name in APP_CLASSES:
        shuffled = [s for s in samples if s.class_name == class_name]
        rng.shuffle(shuffled)
        n = len(shuffled)
        val_n = min(PRODUCTION_SPLIT["max_val"], max(1, round(n * 0.10)))
        test_n = min(PRODUCTION_SPLIT["max_test"], max(1, round(n * 0.10)))
        if n - val_n - test_n < 1:
            val_n = test_n = 0
        train = shuffled[val_n + test_n :][: PRODUCTION_SPLIT["train_cap"]]
        seen.update(s.path.stem for s in shuffled[:val_n])
        seen.update(s.path.stem for s in train)
    return seen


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
        img.save(dst, "JPEG", quality=90)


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
    # Written last: a crashed build has no signature and is rebuilt next time.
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


def phash_bits(gray32) -> int:
    """64-bit DCT perceptual hash of a 32x32 grayscale array."""
    import numpy as np
    from scipy.fft import dct

    coeffs = dct(dct(gray32, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    bits = coeffs > np.median(coeffs[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def phash_dihedral(path: str) -> list[int]:
    """pHash of the photo in all 8 orientations; index 0 is the photo as stored."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        gray = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    hashes = []
    for k in range(4):
        rotated = np.rot90(gray, k)
        hashes.append(phash_bits(rotated))
        hashes.append(phash_bits(np.fliplr(rotated)))
    return hashes


def compute_phashes(paths: list[str], workers: int):
    import numpy as np
    from multiprocessing import Pool

    from tqdm import tqdm

    with Pool(max(1, workers)) as pool:
        hashes = list(tqdm(pool.imap(phash_dihedral, paths, chunksize=64), total=len(paths), desc="Perceptual hashes"))
    return np.array(hashes, dtype=np.uint64).reshape(len(paths), 8)


def nearest_hamming(query_variants, reference, chunk: int = 32):
    """Min Hamming distance of each query (any of its 8 orientations) to the reference hashes."""
    import numpy as np

    n = len(query_variants)
    best = np.full(n, 64, dtype=np.int64)
    best_idx = np.full(n, -1, dtype=np.int64)
    if len(reference) == 0:
        return best, best_idx
    for start in range(0, n, chunk):
        q = query_variants[start : start + chunk]
        dist = popcount64(q[:, :, None] ^ reference[None, None, :]).min(axis=1)  # (c, m)
        best[start : start + chunk] = dist.min(axis=1)
        best_idx[start : start + chunk] = dist.argmin(axis=1)
    return best, best_idx


def lesion_group_overlaps(items: dict[str, list], lookup: dict[str, str]) -> dict[str, int]:
    groups = {s: {group_of(stem_of(i), lookup) for i, _ in items[s]} for s in ("train", "val", "test")}
    return {
        "train&val": len(groups["train"] & groups["val"]),
        "train&test": len(groups["train"] & groups["test"]),
        "val&test": len(groups["val"] & groups["test"]),
    }


def patient_exclusions(items: dict[str, list], patient_by_stem: dict[str, str]) -> dict[str, dict[str, str]]:
    """val/test ids whose PAD-UFES-20 patient appears in an earlier split (train, then val)."""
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
    return excluded


def phash_exclusions(items: dict[str, list], hashes: dict[str, object], max_distance: int) -> tuple[dict, dict]:
    """val photos duplicating train, test photos duplicating train or val."""
    import numpy as np

    excluded: dict[str, dict[str, str]] = {"val": {}, "test": {}}
    report: dict[str, dict] = {}
    train_ids = [i for i, _ in items["train"]]
    val_ids = [i for i, _ in items["val"]]
    checks = [
        ("val", hashes["train"][:, 0], train_ids, "train"),
        ("test", np.concatenate([hashes["train"][:, 0], hashes["val"][:, 0]]), train_ids + val_ids, "train_or_val"),
    ]
    for split, reference, reference_ids, label in checks:
        dist, idx = nearest_hamming(hashes[split], reference)
        split_ids = [i for i, _ in items[split]]
        duplicates = []
        for position in np.flatnonzero(dist <= max_distance):
            query_id, match_id = split_ids[position], reference_ids[idx[position]]
            excluded[split][query_id] = f"near_duplicate_of_{label}"
            duplicates.append({"id": query_id, "matches": match_id, "hamming": int(dist[position])})
        report[split] = {
            "near_duplicates": len(duplicates),
            "distance_histogram_0_to_10": [int((dist == d).sum()) for d in range(11)],
            "examples": sorted(duplicates, key=lambda d: d["hamming"])[:50],
        }
    return excluded, report


class PathDataset:
    """Map-style dataset over image paths (top level so DataLoader workers can pickle it)."""

    def __init__(self, files: list[str], transform):
        self.files, self.transform = files, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        from PIL import Image

        with Image.open(self.files[index]) as img:
            return self.transform(img.convert("RGB"))


def extract_features(paths: list[str], device: str, workers: int):
    """L2-normalised ImageNet ConvNeXt-Tiny features (independent of the trained models)."""
    import numpy as np
    import timm
    import torch

    model = timm.create_model("convnext_tiny", pretrained=True, num_classes=0).to(device).eval()
    loader = torch.utils.data.DataLoader(
        PathDataset(paths, eval_transform(224)), batch_size=128, num_workers=workers, pin_memory=True
    )
    features = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        for images in loader:
            f = model(images.to(device, non_blocking=True)).float()
            features.append(torch.nn.functional.normalize(f, dim=1).cpu())
    del model
    return torch.cat(features).numpy().astype(np.float32)


def max_similarity(query, reference, device: str, exclude_mask_fn=None, chunk: int = 512):
    """Row-wise max cosine similarity of query vs reference (both L2-normalised)."""
    import numpy as np
    import torch

    ref = torch.from_numpy(reference).to(device)
    best = np.empty(len(query), dtype=np.float32)
    best_idx = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk):
        q = torch.from_numpy(query[start : start + chunk]).to(device)
        sims = q @ ref.T
        if exclude_mask_fn is not None:
            mask = exclude_mask_fn(start, start + len(q))
            sims = sims.masked_fill(torch.from_numpy(mask).to(device), -2.0)
        values, indices = sims.max(dim=1)
        best[start : start + len(q)] = values.cpu().numpy()
        best_idx[start : start + len(q)] = indices.cpu().numpy()
    return best, best_idx


def embedding_audit(
    items: dict[str, list], data_dir: Path, lookup: dict[str, str], excluded: dict, args, device: str, rng
) -> tuple[dict[str, set], dict]:
    import numpy as np
    from scipy.stats import binomtest

    paths = {s: [str(data_dir / s / f"{i}.jpg") for i, _ in items[s]] for s in ("train", "val", "test")}
    feats = {s: extract_features(paths[s], device, args.workers) for s in ("train", "val", "test")}
    train_groups = np.array([group_of(stem_of(i), lookup) for i, _ in items["train"]])

    # Null (different lesion) and positive (same lesion, other photo) nearest-neighbour
    # similarities for train photos whose lesion has more than one photo.
    _, inverse, counts = np.unique(train_groups, return_inverse=True, return_counts=True)
    multi = np.flatnonzero(counts[inverse] > 1)
    query = rng.choice(multi, size=min(args.embedding_query_sample, len(multi)), replace=False) if len(multi) else multi
    if len(query) == 0:
        return {"val": set(), "test": set()}, {"note": "no multi-photo lesions in train; audit skipped"}
    same_group = inverse[query][:, None] == inverse[None, :]  # (q, n_train)
    null_nn, _ = max_similarity(feats["train"][query], feats["train"], device, lambda a, b: same_group[a:b])
    not_same_or_self = ~same_group
    not_same_or_self[np.arange(len(query)), query] = True
    pos_nn, _ = max_similarity(feats["train"][query], feats["train"], device, lambda a, b: not_same_or_self[a:b])
    threshold = float(np.quantile(null_nn, 1 - args.embedding_fpr))

    suspicious: dict[str, set] = {}
    report: dict = {
        "feature_extractor": "timm convnext_tiny (ImageNet), cosine similarity",
        "threshold": threshold,
        "target_false_positive_rate": args.embedding_fpr,
        "calibration_queries": int(len(query)),
        "detector_sensitivity_on_known_same_lesion_pairs": float((pos_nn > threshold).mean()),
        "null_nn_similarity_quantiles": {q: float(np.quantile(null_nn, q)) for q in (0.5, 0.9, 0.99, 0.999)},
        "same_lesion_nn_similarity_quantiles": {q: float(np.quantile(pos_nn, q)) for q in (0.1, 0.5, 0.9)},
    }
    train_ids = [i for i, _ in items["train"]]
    for split in ("val", "test"):
        ids = [i for i, _ in items[split]]
        nn, nn_idx = max_similarity(feats[split], feats["train"], device)
        keep = np.array([i not in excluded[split] for i in ids])
        flagged = keep & (nn > threshold)
        n_checked, n_flagged = int(keep.sum()), int(flagged.sum())
        suspicious[split] = {ids[p] for p in np.flatnonzero(flagged)}
        report[split] = {
            "checked": n_checked,
            "above_threshold": n_flagged,
            "rate": n_flagged / n_checked if n_checked else None,
            "expected_rate_if_no_hidden_leakage": args.embedding_fpr,
            "p_value_rate_exceeds_expected": float(
                binomtest(n_flagged, n_checked, args.embedding_fpr, alternative="greater").pvalue
            ) if n_checked else None,
            "per_class_above_threshold": {
                c: int(sum(1 for p in np.flatnonzero(flagged) if ids[p].startswith(c + "/"))) for c in CLASSES
            },
            "top_pairs_for_manual_review": [
                {"id": ids[p], "nearest_train": train_ids[nn_idx[p]], "similarity": float(nn[p])}
                for p in np.argsort(-np.where(keep, nn, -2))[:40]
            ],
        }
    return suspicious, report


def run_leakage_guard(items, data_dir, lookup, patient_by_stem, args, device, rng) -> tuple[dict, dict, dict]:
    """Returns (excluded ids per split with reason, strict-only suspicious ids, report)."""
    overlaps = lesion_group_overlaps(items, lookup)
    print(f"[leakage a] lesion-group overlap between splits: {overlaps}")
    if any(overlaps.values()):
        raise RuntimeError(f"Lesion groups cross split boundaries: {overlaps}. Delete {data_dir} and rebuild.")

    excluded = patient_exclusions(items, patient_by_stem)
    print(f"[leakage b] PAD-UFES-20 patient overlap: val {len(excluded['val'])}, test {len(excluded['test'])} excluded")

    hashes = {}
    for split in ("train", "val", "test"):
        hashes[split] = compute_phashes([str(data_dir / split / f"{i}.jpg") for i, _ in items[split]], args.workers)
    phash_excluded, phash_report = phash_exclusions(items, hashes, args.phash_max_distance)
    for split in ("val", "test"):
        for i, reason in phash_excluded[split].items():
            excluded[split].setdefault(i, reason)
    # A duplicate without lesion_id sits in its own group, so the other photos of its lesion
    # can still be in val/test: exclude the whole lesion of every near-duplicate.
    contaminated = {group_of(stem_of(i), lookup) for s in ("val", "test") for i in phash_excluded[s]}
    propagated = 0
    for split in ("val", "test"):
        for i, _ in items[split]:
            if i not in excluded[split] and group_of(stem_of(i), lookup) in contaminated:
                excluded[split][i] = "same_lesion_as_near_duplicate"
                propagated += 1
    print(
        f"[leakage c] near-duplicates (pHash, 8 orientations, <= {args.phash_max_distance} bits): "
        f"val {phash_report['val']['near_duplicates']}, test {phash_report['test']['near_duplicates']}, "
        f"plus {propagated} other photos of the same lesions"
    )

    suspicious: dict[str, set] = {"val": set(), "test": set()}
    embedding_report: dict = {"skipped": True}
    if not args.skip_embedding_audit:
        suspicious, embedding_report = embedding_audit(items, data_dir, lookup, excluded, args, device, rng)
        for split in ("val", "test"):
            r = embedding_report.get(split)
            if r:
                print(
                    f"[leakage d] {split}: {r['above_threshold']}/{r['checked']} photos above the same-lesion "
                    f"threshold ({r['rate']:.2%} vs {args.embedding_fpr:.0%} expected, p={r['p_value_rate_exceeds_expected']:.3g})"
                )
        print(
            f"[leakage d] detector sensitivity on known same-lesion pairs: "
            f"{embedding_report.get('detector_sensitivity_on_known_same_lesion_pairs', float('nan')):.2f}"
        )

    report = {
        "lesion_group_overlaps": overlaps,
        "excluded_counts": {s: len(excluded[s]) for s in ("val", "test")},
        "excluded_by_reason": {
            s: {r: sum(1 for v in excluded[s].values() if v == r) for r in sorted(set(excluded[s].values()))}
            for s in ("val", "test")
        },
        "excluded_ids": {s: dict(sorted(excluded[s].items())) for s in ("val", "test")},
        "phash": phash_report,
        "embedding": embedding_report,
    }
    return excluded, suspicious, report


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


def predict_logits(model, loader, device: str, tta: bool = False):
    """Returns (plain logits, TTA logits or None, labels)."""
    import torch

    plain, averaged, labels = [], [], []
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            out = model(images).float()
            plain.append(out.cpu())
            if tta:
                total = out.clone()
                for k in range(4):
                    rotated = torch.rot90(images, k, dims=(2, 3))
                    if k:
                        total += model(rotated).float()
                    total += model(torch.flip(rotated, dims=(3,))).float()
                averaged.append((total / 8).cpu())
            labels.append(targets)
    plain_t = torch.cat(plain).numpy()
    return plain_t, (torch.cat(averaged).numpy() if tta else None), torch.cat(labels).numpy()


def balanced_accuracy_np(preds, labels) -> float:
    import numpy as np

    recalls = [float((preds[labels == c] == c).mean()) for c in np.unique(labels)]
    return float(np.mean(recalls)) if recalls else float("nan")


def train_backbone(
    backbone: str, data_dir: Path, checkpoint_path: Path, items: dict, excluded: dict, lookup: dict, args, device: str
) -> None:
    import numpy as np
    import timm
    import torch
    from timm.optim import create_optimizer_v2
    from torchvision import datasets

    recipe = recipe_for(backbone, args)
    state_path = checkpoint_path.with_name(checkpoint_path.stem + "_train_state.pt")
    print(f"\n=== Training {backbone}: {recipe} ===")

    train_set = datasets.ImageFolder(data_dir / "train", transform=train_transform(recipe["imgsz"]))
    val_set = datasets.ImageFolder(data_dir / "val", transform=eval_transform(recipe["imgsz"]))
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
        torch.utils.data.Subset(val_set, val_keep), batch_size=128, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    val_labels = np.array([items["val"][p][1] for p in val_keep])

    expected_draws = np.zeros(len(CLASSES))
    for w, (_, c) in zip(weights, items["train"]):
        expected_draws[c] += w
    print("Expected share of draws per class: " + ", ".join(f"{c} {s:.1%}" for c, s in zip(CLASSES, expected_draws)))

    model = timm.create_model(
        backbone, pretrained=True, num_classes=len(CLASSES),
        drop_rate=recipe["dropout"], drop_path_rate=recipe["drop_path"],
    ).to(device)
    ema = WeightEma(model, recipe["ema_decay"])
    optimizer = create_optimizer_v2(model, opt="adamw", lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    steps_per_epoch = len(train_loader)
    total_steps = recipe["epochs"] * steps_per_epoch
    warmup_steps = recipe["warmup_epochs"] * steps_per_epoch

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = make_grad_scaler(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=recipe["label_smoothing"])

    start_epoch, step = 1, 0
    best = {"score": -1.0, "epoch": 0, "stale": 0}
    history: list[dict] = []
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
            print(f"Resuming {backbone} from epoch {start_epoch} (best balanced acc {best['score']:.4f})")
        else:
            print("Training state recipe differs from the current one; starting from scratch.")

    partial_path = checkpoint_path.with_name(checkpoint_path.stem + "_partial.pt")
    for epoch in range(start_epoch, recipe["epochs"] + 1):
        if best["stale"] >= recipe["patience"]:
            break
        model.train()
        started, running_loss, running_correct, seen = time.time(), 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
                outputs = model(images)
                loss = criterion(outputs, labels)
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
            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)

        val_logits, _, _ = predict_logits(ema.module, val_loader, device)
        val_preds = val_logits.argmax(axis=1)
        val_bal_acc = balanced_accuracy_np(val_preds, val_labels)
        val_acc = float((val_preds == val_labels).mean())
        record = {
            "epoch": epoch, "train_loss": running_loss / seen, "train_acc_augmented": running_correct / seen,
            "val_acc_ema": val_acc, "val_balanced_acc_ema": val_bal_acc, "seconds": round(time.time() - started),
        }
        history.append(record)
        improved = val_bal_acc > best["score"]
        if improved:
            best = {"score": val_bal_acc, "epoch": epoch, "stale": 0}
            torch.save({"model_state_dict": ema.module.state_dict()}, partial_path)
        else:
            best["stale"] += 1
        print(
            f"Epoch {epoch}/{recipe['epochs']}  loss {record['train_loss']:.4f}  train acc (aug) "
            f"{record['train_acc_augmented']:.3f}  val acc {val_acc:.3f}  val bal acc {val_bal_acc:.3f}"
            f"{'  *best*' if improved else ''}  ({record['seconds']}s)"
        )
        torch.save(
            {
                "recipe": recipe, "epoch": epoch, "step": step, "best": best, "history": history,
                "model": model.state_dict(), "ema": ema.module.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
            },
            state_path,
        )
        if best["stale"] >= recipe["patience"]:
            print(f"Early stopping after epoch {epoch} (patience {recipe['patience']})")

    best_weights = torch.load(partial_path, map_location="cpu", weights_only=False)["model_state_dict"]
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_weights,
            "classes": CLASSES,
            "backbone": backbone,
            "imgsz": recipe["imgsz"],
            "split": "lesion_grouped_v2",
            "recipe": recipe,
            "best_val_balanced_acc": best["score"],
            "best_epoch": best["epoch"],
            "history": history,
        },
        checkpoint_path,
    )
    partial_path.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
    print(f"Saved {checkpoint_path} (EMA weights, val balanced acc {best['score']:.4f} at epoch {best['epoch']})")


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


def cached_logits(name: str, path: Path, data_dir: Path, split: str, cache_dir: Path, args, device: str):
    """(plain logits, TTA logits, labels) for a checkpoint on a split, cached on disk."""
    import numpy as np
    import torch
    from torchvision import datasets

    stat = path.stat()
    tag = hashlib.sha1(f"{path.name}|{stat.st_size}|{int(stat.st_mtime)}|{split}".encode()).hexdigest()[:12]
    cache = cache_dir / f"{name}_{split}_{tag}.npz"
    if cache.exists():
        data = np.load(cache)
        return data["plain"], data["tta"], data["labels"]
    model, checkpoint = load_checkpoint_model(path)
    dataset = datasets.ImageFolder(data_dir / split, transform=eval_transform(checkpoint.get("imgsz", 224)))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=args.workers, pin_memory=True)
    plain, tta, labels = predict_logits(model.to(device), loader, device, tta=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, plain=plain, tta=tta, labels=labels)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return plain, tta, labels


# --------------------------------------------------------------------------
# Calibration and ensembling (fitted on clean val only)
# --------------------------------------------------------------------------


def softmax(logits, temperature: float = 1.0):
    import numpy as np

    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def temper_probs(probs, temperature: float):
    import numpy as np

    return softmax(np.log(np.clip(probs, 1e-12, 1.0)), temperature)


def nll(probs, labels) -> float:
    import numpy as np

    return float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean())


def fit_temperature(scores, labels, from_probs: bool = False) -> float:
    import numpy as np

    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.1, 5.0, 200):
        probs = temper_probs(scores, t) if from_probs else softmax(scores, t)
        value = nll(probs, labels)
        if value < best_nll:
            best_t, best_nll = float(t), value
    return best_t


def fit_ensemble(probs_b3_val, probs_convnext_val, labels_val) -> tuple[float, float, list[dict]]:
    """ConvNeXt weight minimising val NLL, then a temperature on the blend."""
    import numpy as np

    sweep = []
    for w in np.round(np.arange(0.0, 1.0001, 0.05), 2):
        blended = (1 - w) * probs_b3_val + w * probs_convnext_val
        sweep.append({
            "weight_convnext": float(w),
            "val_nll": nll(blended, labels_val),
            "val_balanced_acc": balanced_accuracy_np(blended.argmax(axis=1), labels_val),
        })
    best = min(sweep, key=lambda r: r["val_nll"])
    w = best["weight_convnext"]
    temperature = fit_temperature((1 - w) * probs_b3_val + w * probs_convnext_val, labels_val, from_probs=True)
    return w, temperature, sweep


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


def complementarity(probs_a, probs_b, probs_ensemble, labels) -> dict:
    import numpy as np
    from sklearn.metrics import cohen_kappa_score

    pa, pb, pe = probs_a.argmax(axis=1), probs_b.argmax(axis=1), probs_ensemble.argmax(axis=1)
    ha, hb, he = pa == labels, pb == labels, pe == labels
    exactly_one = ha ^ hb
    both_wrong, both_right = ~ha & ~hb, ha & hb
    error_corr = np.corrcoef((~ha).astype(float), (~hb).astype(float))[0, 1] if ha.std() and hb.std() else float("nan")
    return {
        "disagreement_rate": float((pa != pb).mean()),
        "cohen_kappa_predictions": float(cohen_kappa_score(pa, pb)),
        "error_correlation": float(error_corr),
        "accuracy_a": float(ha.mean()),
        "accuracy_b": float(hb.mean()),
        "oracle_accuracy_either_correct": float((ha | hb).mean()),
        "cases_exactly_one_correct": int(exactly_one.sum()),
        "ensemble_correct_when_exactly_one_correct": float(he[exactly_one].mean()) if exactly_one.any() else None,
        "cases_both_wrong": int(both_wrong.sum()),
        "ensemble_fixes_both_wrong": int((both_wrong & he).sum()),
        "cases_both_right": int(both_right.sum()),
        "ensemble_breaks_both_right": int((both_right & ~he).sum()),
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


# --------------------------------------------------------------------------
# Latency
# --------------------------------------------------------------------------


def cpu_latency(path: Path, threads: int) -> dict:
    import statistics

    import torch

    model, checkpoint = load_checkpoint_model(path)
    imgsz = checkpoint.get("imgsz", 224)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    timings = {}
    try:
        with torch.no_grad():
            for label, batch in (("single_crop_ms", 1), ("tta_8_views_ms", 8)):
                x = torch.randn(batch, 3, imgsz, imgsz)
                for _ in range(3):
                    model(x)
                samples = []
                for _ in range(10):
                    started = time.perf_counter()
                    model(x)
                    samples.append((time.perf_counter() - started) * 1000)
                timings[label] = round(statistics.median(samples), 1)
    finally:
        torch.set_num_threads(previous_threads)
    timings["parameters_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    timings["checkpoint_mb"] = round(path.stat().st_size / 1e6, 1)
    timings["cpu_threads"] = threads
    return timings


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""


def print_table(title: str, rows: dict[str, dict]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'variant':34} {'n':>5} {'acc':>6} {'balacc':>6} {'macroF1':>7} {'melRec':>6} {'mel>nev':>8} "
        f"{'nev>mel':>8} {'malAUC':>6} {'melAUC':>6} {'ECE':>5} {'flag%':>5} {'missFlag':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, r in rows.items():
        if r is None:
            print(f"{name:34} (no images in this subset)")
            continue
        a, b, u = r["argmax"], r["binary"], r["uncertainty_flag"]
        print(
            f"{name:34} {a['n']:>5} {fmt(a['accuracy']):>6} {fmt(a['balanced_accuracy']):>6} {fmt(a['macro_f1']):>7} "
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


KEY_METRICS = ("malignant_auroc", "balanced_accuracy", "melanoma_recall", "mel_to_nev_rate", "nev_to_mel_rate")


def gains_and_losses(diff: dict) -> tuple[list[str], list[str]]:
    """Significant changes of A vs B on the key metrics, respecting which direction is better."""
    gains, losses = [], []
    for metric in KEY_METRICS:
        direction = significant(diff[metric])
        better, worse = ("A lower", "A higher") if metric in LOWER_IS_BETTER else ("A higher", "A lower")
        if direction == better:
            gains.append(metric)
        elif direction == worse:
            losses.append(metric)
    return gains, losses


def verdict_improvement(diff: dict) -> str:
    gains, losses = gains_and_losses(diff)
    if losses:
        return f"WORSE on {', '.join(losses)} (significant)" + (f"; better on {', '.join(gains)}" if gains else "")
    if gains:
        return f"IMPROVED: significantly better on {', '.join(gains)}, no significant loss on the key metrics"
    return "no significant difference on the key metrics (" + ", ".join(KEY_METRICS) + ")"


def verdict_architecture(diff_vs_best: dict, best_solo: str, latency_ratio: float | None) -> str:
    gains, losses = gains_and_losses(diff_vs_best)
    cost = f" (ensemble costs ~{latency_ratio:.1f}x the CPU time of {best_solo})" if latency_ratio else ""
    if gains and not losses:
        return f"ENSEMBLE: significantly better than {best_solo} on {', '.join(gains)}{cost}"
    if losses and not gains:
        return f"SINGLE MODEL ({best_solo}): the ensemble is significantly worse on {', '.join(losses)}{cost}"
    if gains and losses:
        return f"MIXED: ensemble better on {', '.join(gains)}, worse on {', '.join(losses)}; decide by clinical priority"
    return (
        f"SINGLE MODEL ({best_solo}) is sufficient: no significant difference vs the ensemble on "
        f"{', '.join(KEY_METRICS)}{cost}"
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "lesion_grouped_v2_cls"
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else workdir / "raw"
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export_v2"
    export_dir.mkdir(parents=True, exist_ok=True)

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    import numpy as np
    import torch

    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    # ---- Data and split ----
    ensure_raw_datasets(raw_dir, args.skip_download)
    ham = collect_ham10000(raw_dir / "ham10000")
    isic = collect_isic2019(raw_dir / "isic2019")
    pad = collect_pad_ufes20(raw_dir / "pad_ufes20")
    samples = dedupe_samples(ham + isic + pad)
    lookup = build_group_lookup(ham, isic, pad)
    patient_by_stem = {s.path.stem: f"pad_patient:{s.patient_id}" for s in pad if s.patient_id}
    print(f"HAM10000: {len(ham)}, ISIC 2019: {len(isic)}, PAD-UFES-20: {len(pad)}, deduped: {len(samples)}")
    if not patient_by_stem:
        print("WARNING: no PAD-UFES-20 patient_id column found; patient-level check (b) is inactive.")

    run1_membership, _ = assign_splits(
        samples, lookup, RUN1_SPLIT["seed"], RUN1_SPLIT["max_val"], RUN1_SPLIT["max_test"], RUN1_SPLIT["train_cap"]
    )
    membership, manifest = assign_splits(
        samples, lookup, RUN1_SPLIT["seed"], RUN1_SPLIT["max_val"], RUN1_SPLIT["max_test"], args.train_cap or None
    )
    for split in ("val", "test"):
        run1_keys = {k for k, v in run1_membership.items() if v == split}
        new_keys = {k for k, v in membership.items() if v == split}
        if run1_keys != new_keys:
            raise RuntimeError(f"{split} selection differs from run 1 ({len(run1_keys ^ new_keys)} images).")
    run1_train = {k for k, v in run1_membership.items() if v == "train"}
    new_train = {k for k, v in membership.items() if v == "train"}
    if not run1_train <= new_train:
        raise RuntimeError("Run 1 train set is not contained in the new train set.")
    print(f"Val/test identical to run 1. Train: run 1 {len(run1_train)} -> now {len(new_train)} images.")
    print(json.dumps(manifest, indent=2))

    signature = membership_signature(membership, samples, args.resize_to)
    signature_file = data_dir / "split_signature.txt"
    if signature_file.exists() and signature_file.read_text(encoding="utf-8").strip() == signature:
        print(f"Dataset present at {data_dir} with a matching split signature, reusing it.")
    else:
        write_dataset(samples, membership, manifest, data_dir, signature, args)

    items = {split: split_items(data_dir, split) for split in ("train", "val", "test")}
    written = {split: len(items[split]) for split in items}
    expected = {split: sum(1 for v in membership.values() if v == split) for split in ("train", "val", "test")}
    if written != expected:
        raise RuntimeError(f"Written dataset {written} does not match the split {expected}; delete {data_dir}.")

    # ---- Leakage guard (before any training or evaluation) ----
    excluded, suspicious, leakage_report = run_leakage_guard(items, data_dir, lookup, patient_by_stem, args, device, rng)
    (export_dir / "leakage_audit.json").write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")

    # ---- Training ----
    checkpoints = {b: export_dir / f"best_{b}_lesiongrouped_v2.pt" for b in BACKBONES}
    for backbone, path in checkpoints.items():
        if path.exists() and not args.retrain:
            print(f"Checkpoint exists, skipping training: {path}")
            continue
        set_seed(args.seed)
        train_backbone(backbone, data_dir, path, items, excluded, lookup, args, device)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ---- Logits for every model on val and test ----
    cache_dir = export_dir / "logits_cache"
    sources: dict[str, Path] = {f"new_{SHORT_NAME[b]}": p for b, p in checkpoints.items()}
    baseline_dir = Path(args.baseline_dir).resolve() if args.baseline_dir else None
    if baseline_dir:
        run1_paths = {f"run1_{SHORT_NAME[b]}": baseline_dir / f"best_{b}_lesiongrouped.pt" for b in BACKBONES}
        if all(p.exists() for p in run1_paths.values()):
            sources.update(run1_paths)
        else:
            print(f"WARNING: run 1 checkpoints not found in {baseline_dir}; skipping the run 1 comparison.")
    production_dir = Path(args.production_dir).resolve() if args.production_dir else None
    if production_dir:
        production_paths = {f"prod_{SHORT_NAME[b]}": production_dir / f"best_{b}.pt" for b in BACKBONES}
        if all(p.exists() for p in production_paths.values()):
            sources.update(production_paths)
        else:
            print(f"WARNING: production checkpoints not found in {production_dir}; skipping that comparison.")

    logits: dict[str, dict] = {}
    labels_by_split: dict[str, object] = {}
    for name, path in sources.items():
        logits[name] = {}
        for split in ("val", "test"):
            plain, tta, labels = cached_logits(name, path, data_dir, split, cache_dir, args, device)
            if split in labels_by_split and not np.array_equal(labels, labels_by_split[split]):
                raise RuntimeError(f"{name}: label order differs on {split}.")
            labels_by_split[split] = labels
            logits[name][split] = {"plain": plain, "tta": tta}

    ids = {split: [i for i, _ in items[split]] for split in ("val", "test")}
    val_clean = np.array([i not in excluded["val"] for i in ids["val"]])
    test_clean = np.array([i not in excluded["test"] for i in ids["test"]])
    test_strict = test_clean & np.array([i not in suspicious["test"] for i in ids["test"]])
    smartphone = np.array([stem_of(i).startswith(SMARTPHONE_PREFIX) for i in ids["test"]])
    y_val, y_test = labels_by_split["val"], labels_by_split["test"]
    y_val_clean = y_val[val_clean]

    # ---- Build variants; everything fitted on clean val ----
    variants: dict[str, dict] = {}  # name -> {"val": probs (all val), "test": probs (all test), "fit": {...}}
    fits: dict[str, dict] = {}

    def add_single(prefix: str) -> None:
        for model_key in ("b3", "convnext"):
            name = f"{prefix}_{model_key}"
            if name not in logits:
                continue
            lv, lt = logits[name]["val"], logits[name]["test"]
            variants[f"{name}/plain"] = {"val": softmax(lv["plain"]), "test": softmax(lt["plain"])}
            t = fit_temperature(lv["tta"][val_clean], y_val_clean)
            variants[f"{name}/tta+T"] = {"val": softmax(lv["tta"], t), "test": softmax(lt["tta"], t)}
            fits[name] = {"temperature_tta": t, "temperature_plain": fit_temperature(lv["plain"][val_clean], y_val_clean)}

    def add_ensemble(prefix: str) -> None:
        b3, cn = f"{prefix}_b3", f"{prefix}_convnext"
        if b3 not in logits or cn not in logits:
            return
        variants[f"{prefix}_ens0.5/plain"] = {
            split: 0.5 * variants[f"{b3}/plain"][split] + 0.5 * variants[f"{cn}/plain"][split] for split in ("val", "test")
        }
        w, t, sweep = fit_ensemble(
            variants[f"{b3}/tta+T"]["val"][val_clean], variants[f"{cn}/tta+T"]["val"][val_clean], y_val_clean
        )
        variants[f"{prefix}_ens/tta+T+w"] = {
            split: temper_probs((1 - w) * variants[f"{b3}/tta+T"][split] + w * variants[f"{cn}/tta+T"][split], t)
            for split in ("val", "test")
        }
        fits[f"{prefix}_ensemble"] = {"weight_convnext": w, "temperature_on_blend": t, "weight_sweep_val": sweep}

    for prefix in ("new", "run1", "prod"):
        add_single(prefix)
        add_ensemble(prefix)

    thresholds = {name: sensitivity_thresholds(v["val"][val_clean], y_val_clean, args) for name, v in variants.items()}

    def score(name: str, mask, detailed: bool = True) -> dict | None:
        if not mask.any():
            return None
        return evaluate(variants[name]["test"][mask], y_test[mask], thresholds[name], args, rng, detailed)

    results: dict = {"clean_test": {}, "strict_test": {}, "fair_vs_production": {}, "by_modality": {}}

    # Production is only scored on the fair subset (it trained on most of this test set).
    comparable = [n for n in variants if not n.startswith("prod_")]
    for name in comparable:
        results["clean_test"][name] = score(name, test_clean)
    print(
        f"\nTest images: {len(y_test)} in split, {int(test_clean.sum())} clean after exclusions, "
        f"{int(test_strict.sum())} strict (also without embedding-suspicious photos)."
    )
    print_table("Clean test: all variants", results["clean_test"])

    final_single = {"b3": "new_b3/tta+T", "convnext": "new_convnext/tta+T"}
    final_ensemble = "new_ens/tta+T+w"
    for name in (final_single["b3"], final_single["convnext"], final_ensemble):
        print_model_detail(name, results["clean_test"][name])

    for name in (final_single["b3"], final_single["convnext"], final_ensemble, "run1_ens0.5/plain"):
        if name not in variants:
            continue
        results["by_modality"][name] = {
            "dermoscopy": score(name, test_clean & ~smartphone, detailed=False),
            "smartphone": score(name, test_clean & smartphone, detailed=False),
        }
    print_table("Clean test, dermoscopy only", {n: r["dermoscopy"] for n, r in results["by_modality"].items()})
    print_table(
        "Clean test, smartphone (PAD-UFES-20) only",
        {n: r["smartphone"] for n, r in results["by_modality"].items() if r["smartphone"]},
    )

    # ---- Decision 1: did quality improve? ----
    decisions: dict = {}
    if "run1_ens0.5/plain" in variants:
        diff = paired_bootstrap(variants[final_ensemble]["test"][test_clean], variants["run1_ens0.5/plain"]["test"][test_clean], y_test[test_clean], args, rng)
        diff_same_postproc = paired_bootstrap(
            variants[final_ensemble]["test"][test_clean], variants["run1_ens/tta+T+w"]["test"][test_clean], y_test[test_clean], args, rng
        )
        decisions["new_vs_run1"] = {
            "a": final_ensemble, "b": "run1_ens0.5/plain", "difference": diff, "verdict": verdict_improvement(diff),
            "training_only": {
                "a": final_ensemble, "b": "run1_ens/tta+T+w", "difference": diff_same_postproc,
                "verdict": verdict_improvement(diff_same_postproc),
            },
        }
        print_paired(f"NEW final ensemble minus RUN 1 ensemble (as run 1 reported), clean test", diff)
        print_paired("NEW minus RUN 1 with the same TTA+calibration (isolates the training changes)", diff_same_postproc)
        print(f"VERDICT quality: {decisions['new_vs_run1']['verdict']}")

    if "prod_ens0.5/plain" in variants:
        production_seen = {group_of(s, lookup) for s in replay_production_seen_stems(samples)}
        fair = test_clean & np.array([group_of(stem_of(i), lookup) not in production_seen for i in ids["test"]])
        if fair.sum() < 30:
            print(f"\nWARNING: fair subset has only {int(fair.sum())} images; skipping the production comparison.")
            decisions["new_vs_production_fair"] = {"n": int(fair.sum()), "skipped": "fewer than 30 images"}
        else:
            for name in (final_ensemble, "prod_ens0.5/plain", final_single["b3"], final_single["convnext"]):
                results["fair_vs_production"][name] = score(name, fair)
            print_table(
                f"Fair subset (lesions unseen by production and new models), n={int(fair.sum())}",
                results["fair_vs_production"],
            )
            diff = paired_bootstrap(
                variants[final_ensemble]["test"][fair], variants["prod_ens0.5/plain"]["test"][fair], y_test[fair], args, rng
            )
            decisions["new_vs_production_fair"] = {
                "n": int(fair.sum()), "difference": diff, "verdict": verdict_improvement(diff),
                "note": "Production thresholds/temperature come from val photos it may have trained on; "
                        "compare AUROC and argmax metrics, not its operating points.",
            }
            print_paired("NEW final ensemble minus PRODUCTION ensemble, fair subset", diff)
            print(f"VERDICT vs production: {decisions['new_vs_production_fair']['verdict']}")

    # ---- Decision 2: ensemble or single model? ----
    val_bal_acc = {
        key: balanced_accuracy_np(variants[name]["val"][val_clean].argmax(axis=1), y_val_clean)
        for key, name in final_single.items()
    }
    best_key = max(val_bal_acc, key=val_bal_acc.get)
    other_key = "convnext" if best_key == "b3" else "b3"
    ens_test = variants[final_ensemble]["test"][test_clean]
    solo_test = {k: variants[final_single[k]]["test"][test_clean] for k in final_single}
    y_clean = y_test[test_clean]

    latency = {}
    for backbone, path in checkpoints.items():
        try:
            latency[SHORT_NAME[backbone]] = cpu_latency(path, args.cpu_threads)
        except Exception as exc:  # latency is informative only
            print(f"Latency benchmark failed for {backbone}: {exc}")
    latency_ratio = None
    if len(latency) == 2:
        total = sum(v["single_crop_ms"] for v in latency.values())
        total_tta = sum(v["tta_8_views_ms"] for v in latency.values())
        latency_ratio = total / latency[best_key]["single_crop_ms"]
        latency["ensemble_single_crop_ms"] = round(total, 1)
        latency["ensemble_tta_8_views_ms"] = round(total_tta, 1)

    diff_best = paired_bootstrap(ens_test, solo_test[best_key], y_clean, args, rng)
    diff_other = paired_bootstrap(ens_test, solo_test[other_key], y_clean, args, rng)
    diff_solos = paired_bootstrap(solo_test["b3"], solo_test["convnext"], y_clean, args, rng)
    decisions["ensemble_vs_single"] = {
        "best_single_by_val_balanced_accuracy": final_single[best_key],
        "val_balanced_accuracy": {final_single[k]: v for k, v in val_bal_acc.items()},
        "ensemble_minus_best_single": diff_best,
        "ensemble_minus_other_single": diff_other,
        "b3_minus_convnext": diff_solos,
        "mcnemar_ensemble_vs_best_single": mcnemar_report(ens_test, solo_test[best_key], y_clean),
        "mcnemar_b3_vs_convnext": mcnemar_report(solo_test["b3"], solo_test["convnext"], y_clean),
        "complementarity_b3_convnext": complementarity(solo_test["b3"], solo_test["convnext"], ens_test, y_clean),
        "cpu_latency": latency,
        "verdict": verdict_architecture(diff_best, final_single[best_key], latency_ratio),
    }
    print_paired(f"ENSEMBLE minus best single model ({final_single[best_key]}, chosen on val)", diff_best)
    print_paired(f"ENSEMBLE minus the other single model ({final_single[other_key]})", diff_other)
    print_paired("B3 minus ConvNeXt", diff_solos)
    comp = decisions["ensemble_vs_single"]["complementarity_b3_convnext"]
    print(
        f"\nComplementarity: models disagree on {comp['disagreement_rate']:.1%}, error correlation "
        f"{comp['error_correlation']:.2f}, oracle accuracy {comp['oracle_accuracy_either_correct']:.3f}; "
        f"ensemble right in {fmt(comp['ensemble_correct_when_exactly_one_correct'])} of {comp['cases_exactly_one_correct']} "
        f"split decisions, fixes {comp['ensemble_fixes_both_wrong']}/{comp['cases_both_wrong']} double errors, "
        f"breaks {comp['ensemble_breaks_both_right']}/{comp['cases_both_right']} double hits"
    )
    mc = decisions["ensemble_vs_single"]["mcnemar_ensemble_vs_best_single"]
    print("McNemar ensemble vs best single (only-ensemble-correct / only-single-correct, p): " + "; ".join(
        f"{k} {v['only_a_correct']}/{v['only_b_correct']} p={v['p_value_exact']:.3f}" for k, v in mc.items()
    ))
    print(f"CPU latency ({args.cpu_threads} threads): {json.dumps(latency)}")
    print(f"VERDICT architecture: {decisions['ensemble_vs_single']['verdict']}")

    # ---- Strict subset: headline numbers without embedding-suspicious photos ----
    strict_names = [final_single["b3"], final_single["convnext"], final_ensemble] + (
        ["run1_ens0.5/plain"] if "run1_ens0.5/plain" in variants else []
    )
    for name in strict_names:
        results["strict_test"][name] = score(name, test_strict, detailed=False)
    print_table("Strict test (clean minus embedding-suspicious photos)", results["strict_test"])
    if "run1_ens0.5/plain" in variants and test_strict.sum() >= 30:
        strict_diff = paired_bootstrap(
            variants[final_ensemble]["test"][test_strict], variants["run1_ens0.5/plain"]["test"][test_strict],
            y_test[test_strict], args, rng,
        )
        decisions["new_vs_run1_strict"] = {"difference": strict_diff, "verdict": verdict_improvement(strict_diff)}
        print_paired("NEW final ensemble minus RUN 1 ensemble, strict test", strict_diff)
        print(f"VERDICT quality on strict test: {decisions['new_vs_run1_strict']['verdict']}")

    # ---- Outputs ----
    with (export_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        names = [n for n in variants if not n.startswith("prod_")] + [n for n in variants if n.startswith("prod_")]
        writer.writerow(
            ["id", "true_class", "clean", "strict", "smartphone", "exclusion_reason"]
            + [f"{n}:{col}" for n in names for col in ("pred", "p_malignant", "p_melanoma")]
        )
        mal = [CLASSES.index(c) for c in BINARY_TASKS["malignant"]]
        mel = CLASSES.index("melanoma")
        for row, item_id in enumerate(ids["test"]):
            values = [item_id, CLASSES[y_test[row]], int(test_clean[row]), int(test_strict[row]), int(smartphone[row]),
                      excluded["test"].get(item_id, "")]
            for n in names:
                p = variants[n]["test"][row]
                values += [CLASSES[int(p.argmax())], round(float(p[mal].sum()), 5), round(float(p[mel]), 5)]
            writer.writerow(values)

    best_backbone = next(b for b in BACKBONES if SHORT_NAME[b] == best_key)
    config = {
        "ensemble": {
            "model_paths": [checkpoints[b].name for b in BACKBONES],
            "weights": [1 - fits["new_ensemble"]["weight_convnext"], fits["new_ensemble"]["weight_convnext"]],
            "per_model_temperature_tta": [fits["new_b3"]["temperature_tta"], fits["new_convnext"]["temperature_tta"]],
            "temperature_on_blend": fits["new_ensemble"]["temperature_on_blend"],
            "tta": "mean logits over 8 dihedral views, then per-model temperature, blend, blend temperature",
            "sensitivity_thresholds_val": {t: {f"{k:g}": v for k, v in th.items()} for t, th in thresholds[final_ensemble].items()},
        },
        "best_single_model": {
            "model_path": checkpoints[best_backbone].name,
            "temperature_tta": fits[f"new_{best_key}"]["temperature_tta"],
            "temperature_plain": fits[f"new_{best_key}"]["temperature_plain"],
            "sensitivity_thresholds_val": {
                t: {f"{k:g}": v for k, v in th.items()} for t, th in thresholds[final_single[best_key]].items()
            },
        },
        "backend_without_changes": {
            "DERMAVISION_CLASSIFICATION_BACKEND": "ensemble",
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS": ",".join(checkpoints[b].name for b in BACKBONES),
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS": f"{1 - fits['new_ensemble']['weight_convnext']:g},{fits['new_ensemble']['weight_convnext']:g}",
            "note": "Plain inference only: matches the */plain rows, not tta+T. Calibration/TTA need backend support.",
        },
    }
    (export_dir / "improved_ensemble_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    training_history = {}
    for backbone, path in checkpoints.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        training_history[backbone] = {
            k: checkpoint.get(k) for k in ("recipe", "best_val_balanced_acc", "best_epoch", "history")
        }
    summary = {
        "data_dir": str(data_dir),
        "split": {"manifest": manifest, "run1_train_images": len(run1_train), "new_train_images": len(new_train)},
        "test_images": {"split": int(len(y_test)), "clean": int(test_clean.sum()), "strict": int(test_strict.sum()),
                        "smartphone_clean": int((test_clean & smartphone).sum())},
        "val_images": {"split": int(len(y_val)), "clean": int(val_clean.sum())},
        "leakage_summary": {k: leakage_report[k] for k in ("lesion_group_overlaps", "excluded_counts", "excluded_by_reason")},
        "training": training_history,
        "fits_on_clean_val": fits,
        "decisions": decisions,
        "results": results,
    }
    summary_path = export_dir / "improved_ensemble_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nSaved: {summary_path}\n       {export_dir / 'leakage_audit.json'}\n       "
        f"{export_dir / 'test_predictions.csv'}\n       {export_dir / 'improved_ensemble_config.json'}"
    )


if __name__ == "__main__":
    main()
