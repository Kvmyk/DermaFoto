"""Clinical-style evaluation of the production Stage B ensemble
(EfficientNet-B3 + ConvNeXt-Tiny, 0.5/0.5) -- measurement only, no retraining.

Why this exists (TODO.md, 2026-09-13 literature review): every number
reported so far is argmax accuracy / melanoma recall on an in-distribution
test split. The literature (npj Digit. Med. 2024, JAMA Dermatology 2026
prospective meta-analysis, ISIC 2024) reports malignant-vs-benign AUROC,
partial AUC in the high-sensitivity region, sensitivity-targeted operating
points and calibration, and consistently finds large drops on smartphone
images. None of that was measured for this project. This script measures it.

What it does, in one run:
1) Reuses the ORIGINAL split the production checkpoints were trained on
   (`balanced_yolo_cls`, rebuilt with the exact same code if missing) and
   first reproduces the documented baseline (84.2% accuracy) as a guard --
   a mismatch means the checkpoints don't belong to this split.
2) Splits every result by image modality using the filename: PAD-UFES-20
   files (`PAT_*`) are clinical smartphone photos, everything else
   (HAM10000 / ISIC 2019, `ISIC_*`) is dermoscopy.
3) Builds a LESION-CLEAN subset of the original test split: test images
   whose lesion (`lesion_id` from HAM10000 / ISIC 2019 metadata /
   PAD-UFES-20) has no photo in train or val. This is the correct way to
   check lesion-level leakage for already-trained checkpoints.
   NOTE: the earlier audit_lesion_split_colab.py drew a NEW test split from
   the whole pool, so its test images could have been training images of
   the production checkpoints. If --lesion-safe-dir points at that audit's
   dataset, this script counts how many of its test images were in the
   production train split, to quantify that contamination.
4) Metrics per subset (all / dermoscopy / smartphone):
   - argmax metrics: accuracy, balanced accuracy, macro F1, melanoma recall,
     mel->nev and nev->mel counts
   - binary tasks scored by summed probabilities: "malignant" (melanoma +
     BCC, frontend risk tier "high"), "needs_consultation" (+ actinic
     keratoses, tiers high+moderate), "melanoma" alone:
     AUROC, ISIC 2024 pAUC above 80% TPR, both with bootstrap 95% CI
   - operating points: thresholds chosen on the VAL split for target
     sensitivities (default 90/95/98%), then applied to test -- sensitivity,
     specificity, false alarms per 100 benign lesions, and benign lesions
     flagged per detected cancer at assumed real-world prevalences
   - current product rule (argmax lands in a positive class) for comparison
   - calibration: expected calibration error of the top-1 confidence
   - backend uncertainty flag (confidence < 0.65 or top-2 margin < 0.1):
     how often it fires, accuracy flagged vs unflagged, and how many missed
     cancers it catches
5) Writes clinical_metrics_summary.json plus ROC and reliability plots.

Limitations to keep in mind when reading the output: test images are whole
dermoscopic/clinical photos, not Stage A crops, so this is Stage B only.
PAD-UFES-20 photos were taken by clinicians in a clinic, so the smartphone
subset is a lower bound on the drop for at-home photos, and it contains few
melanomas (wide intervals).

Fully self-contained, paste-into-one-Colab-cell like the other *_colab.py
scripts (dataset code is duplicated on purpose). Usage (Colab), with the
dataset and both checkpoints on Drive:

    sys.argv = ["evaluate_clinical_metrics_colab.py",
                "--workdir", "/content/drive/MyDrive/dermavision_cls_repair"]
    main()

Optional: --lesion-safe-dir /content/drive/MyDrive/dermavision_lesion_audit/lesion_safe_cls_test500
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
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

# Binary tasks mirror the frontend risk tiers (frontend/lib/lesion-classes.ts).
BINARY_TASKS = {
    "malignant": ("melanoma", "basal_cell_carcinoma"),
    "needs_consultation": ("melanoma", "basal_cell_carcinoma", "actinic_keratoses"),
    "melanoma": ("melanoma",),
}

# Documented production baseline (TODO.md), original per-image split.
BASELINE_ACCURACY = 0.842
BASELINE_TOLERANCE = 0.01

SMARTPHONE_PREFIX = "PAT_"


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    source: str
    key: str
    lesion_id: str = ""


def parse_args() -> argparse.Namespace:
    if "__file__" in globals():
        default_backend = Path(__file__).resolve().parents[1]
    else:
        default_backend = Path.cwd()
    parser = argparse.ArgumentParser(
        description="Clinical-style metrics for the production Stage B ensemble (no retraining)."
    )
    parser.add_argument("--workdir", default="/content/dermavision_cls_repair")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Original split (train/val/test). Default: <workdir>/balanced_yolo_cls",
    )
    parser.add_argument("--raw-dir", default=None, help="Raw Kaggle downloads. Default: <workdir>/raw")
    parser.add_argument("--backend-dir", default=str(default_backend))
    parser.add_argument("--b3-path", default=None, help="Default: <workdir>/export/best_efficientnet_b3.pt")
    parser.add_argument("--convnext-path", default=None, help="Default: <workdir>/export/best_convnext_tiny.pt")
    parser.add_argument("--export-dir", default=None, help="Default: <workdir>/export/clinical_metrics")
    parser.add_argument(
        "--ensemble-weight",
        type=float,
        default=0.5,
        help="ConvNeXt weight in the blend (B3 weight = 1 - this). Production uses 0.5.",
    )
    parser.add_argument(
        "--lesion-safe-dir",
        default=None,
        help="Optional: dataset built by audit_lesion_split_colab.py, to count how many of its "
        "test images were in the production train split.",
    )
    parser.add_argument("--target-sensitivities", default="0.90,0.95,0.98")
    parser.add_argument("--prevalences", default="0.01,0.05")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.65)
    parser.add_argument("--margin-threshold", type=float, default=0.1)
    parser.add_argument("--min-tpr", type=float, default=0.8, help="pAUC region, ISIC 2024 uses 0.8.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    # Only used if the original split has to be rebuilt; must match training.
    parser.add_argument("--target-train-per-class", type=int, default=3000)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    parser.add_argument("--max-test-per-class", type=int, default=200)
    parser.add_argument("--resize-to", type=int, default=320)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime arguments: {' '.join(unknown)}")
    return args


# --------------------------------------------------------------------------
# Setup and downloads
# --------------------------------------------------------------------------


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_python_packages(no_install: bool) -> None:
    if no_install:
        return
    packages = [
        "timm", "scikit-learn", "pillow", "torch", "torchvision",
        "kaggle", "pandas", "tqdm", "matplotlib", "numpy",
    ]
    run([sys.executable, "-m", "pip", "install", "-q", *packages])


def ensure_kaggle_token() -> None:
    import os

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
# Sample collection (same order and dedupe as the training scripts, so a
# rebuilt split is identical; lesion_id is carried along for the leakage check)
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
    df = pd.read_csv(metadata)

    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        dx = clean(getattr(row, "dx", "")).lower()
        image_id = clean(getattr(row, "image_id", ""))
        class_name = HAM_DX_MAP.get(dx)
        path = images.get(image_id)
        if class_name and path:
            samples.append(
                Sample(
                    path=path,
                    class_name=class_name,
                    source="ham10000",
                    key=f"ham10000:{image_id}",
                    lesion_id=clean(getattr(row, "lesion_id", "")),
                )
            )
    return samples


def isic_lesion_ids(root: Path) -> dict[str, str]:
    import pandas as pd

    lesion_by_image: dict[str, str] = {}
    for meta_path in sorted(root.rglob("*Metadata*.csv")) + sorted(root.rglob("*metadata*.csv")):
        meta_df = pd.read_csv(meta_path)
        image_col = next((c for c in ("image", "image_id", "Image", "ID") if c in meta_df.columns), None)
        if image_col is None or "lesion_id" not in meta_df.columns:
            continue
        for row in meta_df.itertuples(index=False):
            lesion_by_image[clean(getattr(row, image_col))] = clean(getattr(row, "lesion_id"))
        break
    return lesion_by_image


def collect_isic2019_from_csv(root: Path) -> list[Sample]:
    import pandas as pd

    candidates = sorted(root.rglob("*GroundTruth*.csv")) + sorted(root.rglob("*groundtruth*.csv"))
    if not candidates:
        return []

    images = image_index(root)
    df = pd.read_csv(candidates[0])
    image_column = next((c for c in ("image", "image_id", "Image", "ID") if c in df.columns), None)
    if image_column is None:
        return []

    lesion_by_image = isic_lesion_ids(root)
    available_columns = [column for column in ISIC_COLUMN_MAP if column in df.columns]
    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        image_id = str(getattr(row, image_column)).strip()
        class_scores = [(column, float(getattr(row, column))) for column in available_columns]
        if not class_scores:
            continue
        best_column, best_score = max(class_scores, key=lambda item: item[1])
        if best_score <= 0:
            continue
        path = images.get(image_id)
        if path:
            samples.append(
                Sample(
                    path=path,
                    class_name=ISIC_COLUMN_MAP[best_column],
                    source="isic2019",
                    key=f"isic2019:{image_id}",
                    lesion_id=lesion_by_image.get(image_id, ""),
                )
            )
    return samples


def collect_isic2019_from_folders(root: Path) -> list[Sample]:
    samples: list[Sample] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        folder_key = path.parent.name.strip().lower().replace(" ", "_").replace("-", "_")
        class_name = FOLDER_NAME_MAP.get(folder_key)
        if class_name:
            samples.append(Sample(path=path, class_name=class_name, source="isic2019", key=f"isic2019:{path.stem}"))
    return samples


def collect_isic2019(root: Path) -> list[Sample]:
    samples = collect_isic2019_from_csv(root)
    if samples:
        return samples
    return collect_isic2019_from_folders(root)


def collect_pad_ufes20(root: Path) -> list[Sample]:
    import pandas as pd

    metadata = find_first(root, ("metadata.csv",))
    if metadata is None:
        raise FileNotFoundError(f"Cannot find metadata.csv under {root}")
    images = image_index(root)
    df = pd.read_csv(metadata)

    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        diagnostic = clean(getattr(row, "diagnostic", "")).upper()
        image_id = clean(getattr(row, "img_id", ""))
        class_name = PAD_UFES_DIAGNOSTIC_MAP.get(diagnostic)
        path = images.get(Path(image_id).stem)
        if class_name and path:
            samples.append(
                Sample(
                    path=path,
                    class_name=class_name,
                    source="pad_ufes20",
                    key=f"pad_ufes20:{image_id}",
                    lesion_id=clean(getattr(row, "lesion_id", "")),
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


def collect_all(raw_dir: Path) -> tuple[list[Sample], list[Sample], list[Sample]]:
    ham = collect_ham10000(raw_dir / "ham10000")
    isic = collect_isic2019(raw_dir / "isic2019")
    pad = collect_pad_ufes20(raw_dir / "pad_ufes20")
    print(f"HAM10000: {len(ham)}, ISIC 2019: {len(isic)}, PAD-UFES-20: {len(pad)}")
    return ham, isic, pad


# --------------------------------------------------------------------------
# Original split (identical to train_efficientnet_cls_colab.py)
# --------------------------------------------------------------------------


def split_class_samples(
    class_samples: list[Sample], max_val: int, max_test: int, rng: random.Random
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    shuffled = class_samples[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    val_n = min(max_val, max(1, round(n * 0.10)))
    test_n = min(max_test, max(1, round(n * 0.10)))
    if n - val_n - test_n < 1:
        val_n = 0
        test_n = 0

    return shuffled[val_n + test_n :], shuffled[:val_n], shuffled[val_n : val_n + test_n]


def copy_sample(sample: Sample, destination_dir: Path, resize_to: int) -> None:
    from PIL import Image

    destination_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(sample.path) as img:
        img = img.convert("RGB")
        if max(img.size) > resize_to:
            img.thumbnail((resize_to, resize_to), Image.LANCZOS)
        img.save(destination_dir / f"{sample.path.stem}.jpg", "JPEG", quality=90)


def build_dataset(samples: list[Sample], output_dir: Path, args: argparse.Namespace) -> None:
    from tqdm import tqdm

    if output_dir.exists():
        shutil.rmtree(output_dir)

    rng = random.Random(args.seed)
    by_class: dict[str, list[Sample]] = {class_name: [] for class_name in APP_CLASSES}
    for sample in samples:
        by_class[sample.class_name].append(sample)

    manifest: dict[str, dict[str, int]] = {}
    for class_name in APP_CLASSES:
        class_samples = by_class[class_name]
        if not class_samples:
            raise RuntimeError(f"No samples for class: {class_name}")
        train, val, test = split_class_samples(
            class_samples, max_val=args.max_val_per_class, max_test=args.max_test_per_class, rng=rng
        )
        for split_name, split_samples in (("val", val), ("test", test)):
            for sample in tqdm(split_samples, desc=f"Copy {split_name}/{class_name}", leave=False):
                copy_sample(sample, output_dir / split_name / class_name, args.resize_to)
        selected_train = train[: args.target_train_per_class]
        for sample in tqdm(selected_train, desc=f"Copy train/{class_name}", leave=False):
            copy_sample(sample, output_dir / "train" / class_name, args.resize_to)
        manifest[class_name] = {
            "raw_total": len(class_samples),
            "train_written": len(selected_train),
            "val_written": len(val),
            "test_written": len(test),
        }

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def ensure_dataset(data_dir: Path, raw_dir: Path, args: argparse.Namespace) -> None:
    if all((data_dir / split).is_dir() for split in ("train", "val", "test")):
        print(f"Original split present at {data_dir}, reusing it.")
        return
    print(f"No dataset at {data_dir}, rebuilding the original split from raw sources...")
    ensure_raw_datasets(raw_dir, args.skip_download)
    ham, isic, pad = collect_all(raw_dir)
    build_dataset(dedupe_samples(ham + isic + pad), data_dir, args)


# --------------------------------------------------------------------------
# Lesion grouping
# --------------------------------------------------------------------------


def build_lesion_lookup(raw_dir: Path) -> dict[str, str] | None:
    """Image stem -> lesion group key. HAM10000 and ISIC 2019 share lesion ids
    (e.g. HAM_0000118) for the same images, so they get a common namespace."""
    try:
        ham, isic, pad = collect_all(raw_dir)
    except FileNotFoundError as error:
        print(f"WARNING: raw metadata unavailable ({error}); skipping the lesion-clean subset.")
        return None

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
            "WARNING: no ISIC 2019 lesion_id metadata found. ISIC-only images (not from HAM10000) "
            "are treated as their own lesion, so leakage among them is not ruled out."
        )
    print(f"Lesion lookup covers {len(lookup)} images.")
    return lookup


def split_stems(data_dir: Path, split: str) -> set[str]:
    return {
        path.stem
        for path in (data_dir / split).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def group_of(stem: str, lookup: dict[str, str]) -> str:
    return lookup.get(stem, f"img:{stem}")


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------


def resolve_checkpoint(explicit: str | None, name: str, workdir: Path, backend_dir: Path) -> Path:
    if explicit:
        return Path(explicit).resolve()
    for candidate in (workdir / "export" / name, backend_dir / name):
        if candidate.exists():
            return candidate
    return workdir / "export" / name


def load_checkpoint_model(path: Path):
    import timm
    import torch

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Pass --b3-path/--convnext-path.")
    checkpoint = torch.load(path, map_location="cpu")
    classes: list[str] = checkpoint["classes"]
    backbone = checkpoint.get("backbone", path.stem)
    imgsz = checkpoint.get("imgsz", 224)
    model = timm.create_model(backbone, pretrained=False, num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes, backbone, imgsz


def build_eval_loader(data_dir: Path, split: str, imgsz: int, batch: int, workers: int):
    """Same preprocessing as backend/main.py's EfficientNetClassifierBackend."""
    import torch
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(data_dir / split, transform=transform)
    if dataset.classes != sorted(APP_CLASSES):
        raise RuntimeError(f"Unexpected class folders: {dataset.classes}")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )
    return loader, dataset


def collect_probs(model, loader, device: str):
    import torch

    model = model.to(device)
    probs, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device, non_blocking=True))
            probs.append(torch.softmax(logits, dim=1).cpu())
            labels.append(targets)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def ensemble_predictions(models, data_dir: Path, split: str, args: argparse.Namespace, device: str):
    import numpy as np

    blended = None
    labels_ref = None
    stems: list[str] = []
    weights = (1 - args.ensemble_weight, args.ensemble_weight)
    for (model, imgsz), weight in zip(models, weights):
        loader, dataset = build_eval_loader(data_dir, split, imgsz, args.batch, args.workers)
        probs, labels = collect_probs(model, loader, device)
        if labels_ref is None:
            labels_ref = labels
            stems = [Path(path).stem for path, _ in dataset.samples]
            blended = weight * probs
        else:
            if not np.array_equal(labels, labels_ref):
                raise RuntimeError("Label order differs between models; dataset mismatch.")
            blended = blended + weight * probs
    return blended, labels_ref, stems


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def isic_pauc(y_true, scores, min_tpr: float) -> float:
    """ISIC 2024 challenge metric: partial AUC above min_tpr, range [0, 1 - min_tpr]."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    v_gt = np.abs(np.asarray(y_true) - 1)
    v_pred = -1.0 * np.asarray(scores)
    max_fpr = abs(1 - min_tpr)
    scaled = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    return float(0.5 * max_fpr**2 + (max_fpr - 0.5 * max_fpr**2) / (1.0 - 0.5) * (scaled - 0.5))


def bootstrap_ci(metric_fn, y_true, scores, n_boot: int, rng) -> list[float] | None:
    import numpy as np

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        values.append(metric_fn(y_true[idx], scores[idx]))
    if len(values) < n_boot * 0.5:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def wilson_ci(successes: int, total: int) -> list[float] | None:
    import math

    if total == 0:
        return None
    z = 1.96
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return [centre - half, centre + half]


def threshold_for_sensitivity(y_true, scores, target: float) -> float:
    """Highest threshold whose sensitivity on (y_true, scores) reaches target."""
    import numpy as np

    positives = np.sort(np.asarray(scores)[np.asarray(y_true) == 1])[::-1]
    if len(positives) == 0:
        return 0.5
    needed = int(np.ceil(target * len(positives)))
    return float(positives[max(needed - 1, 0)])


def operating_point(y_true, predicted_positive, prevalences: list[float]) -> dict:
    import numpy as np

    y_true = np.asarray(y_true).astype(bool)
    predicted_positive = np.asarray(predicted_positive).astype(bool)
    tp = int((y_true & predicted_positive).sum())
    fn = int((y_true & ~predicted_positive).sum())
    fp = int((~y_true & predicted_positive).sum())
    tn = int((~y_true & ~predicted_positive).sum())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")

    benign_per_cancer = {}
    for prevalence in prevalences:
        if sensitivity > 0:
            value = (1 - specificity) * (1 - prevalence) / (sensitivity * prevalence)
            benign_per_cancer[f"{prevalence:g}"] = round(value, 2)

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "sensitivity": sensitivity,
        "sensitivity_ci95": wilson_ci(tp, tp + fn),
        "specificity": specificity,
        "specificity_ci95": wilson_ci(tn, tn + fp),
        "false_alarms_per_100_benign": round(100 * (1 - specificity), 1) if tn + fp else None,
        "benign_flagged_per_detected_cancer_at_prevalence": benign_per_cancer,
    }


def expected_calibration_error(probs, labels, n_bins: int = 15) -> tuple[float, list[dict]]:
    import numpy as np

    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bins = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if not mask.any():
            continue
        bin_conf = float(confidence[mask].mean())
        bin_acc = float(correct[mask].mean())
        ece += mask.mean() * abs(bin_acc - bin_conf)
        bins.append({"low": float(low), "high": float(high), "n": int(mask.sum()), "confidence": bin_conf, "accuracy": bin_acc})
    return float(ece), bins


def argmax_metrics(probs, labels, class_names: list[str]) -> dict:
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score

    preds = probs.argmax(axis=1)
    present = sorted(set(labels.tolist()))
    matrix = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    mel = class_names.index("melanoma")
    nev = class_names.index("melanocytic_nevus")
    per_class_recall = recall_score(labels, preds, labels=present, average=None, zero_division=0)

    return {
        "n": int(len(labels)),
        "n_per_class": {class_names[i]: int((labels == i).sum()) for i in range(len(class_names))},
        "accuracy": float((preds == labels).mean()),
        "accuracy_ci95": wilson_ci(int((preds == labels).sum()), len(labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, labels=present, average="macro", zero_division=0)),
        "recall_per_class": {class_names[i]: float(r) for i, r in zip(present, per_class_recall)},
        "melanoma_recall_ci95": wilson_ci(int(matrix[mel, mel]), int(matrix[mel].sum())),
        "mel_to_nev": f"{int(matrix[mel, nev])}/{int(matrix[mel].sum())}",
        "nev_to_mel": f"{int(matrix[nev, mel])}/{int(matrix[nev].sum())}",
        "confusion_matrix": matrix.tolist(),
    }


def uncertainty_flag_metrics(probs, labels, class_names: list[str], args: argparse.Namespace) -> dict:
    import numpy as np

    sorted_probs = np.sort(probs, axis=1)
    top1 = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    flagged = (top1 < args.uncertainty_threshold) | (margin < args.margin_threshold)
    correct = probs.argmax(axis=1) == labels

    malignant_idx = [class_names.index(c) for c in BINARY_TASKS["malignant"]]
    is_malignant = np.isin(labels, malignant_idx)
    predicted_malignant = np.isin(probs.argmax(axis=1), malignant_idx)
    missed_cancer = is_malignant & ~predicted_malignant

    return {
        "flag_rate": float(flagged.mean()),
        "accuracy_unflagged": float(correct[~flagged].mean()) if (~flagged).any() else None,
        "accuracy_flagged": float(correct[flagged].mean()) if flagged.any() else None,
        "missed_cancers_total": int(missed_cancer.sum()),
        "missed_cancers_flagged": int((missed_cancer & flagged).sum()),
    }


def binary_task_metrics(
    probs, labels, class_names: list[str], task: str, thresholds: dict[float, float], args, rng
) -> dict:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    positive_idx = [class_names.index(c) for c in BINARY_TASKS[task]]
    y_true = np.isin(labels, positive_idx).astype(int)
    scores = probs[:, positive_idx].sum(axis=1)
    prevalences = [float(p) for p in args.prevalences.split(",") if p.strip()]

    result: dict = {"n_positive": int(y_true.sum()), "n_negative": int(len(y_true) - y_true.sum())}
    result["current_rule_argmax"] = operating_point(y_true, np.isin(probs.argmax(axis=1), positive_idx), prevalences)

    if y_true.min() == y_true.max():
        result["note"] = "only one class present, AUROC/pAUC undefined"
        return result

    result["auroc"] = float(roc_auc_score(y_true, scores))
    result["auroc_ci95"] = bootstrap_ci(roc_auc_score, y_true, scores, args.bootstrap, rng)
    pauc = lambda y, s: isic_pauc(y, s, args.min_tpr)  # noqa: E731
    result["pauc_above_tpr"] = args.min_tpr
    result["pauc"] = pauc(y_true, scores)
    result["pauc_max"] = 1 - args.min_tpr
    result["pauc_ci95"] = bootstrap_ci(pauc, y_true, scores, args.bootstrap, rng)
    result["operating_points_val_thresholds"] = {
        f"{target:g}": {"threshold": threshold, **operating_point(y_true, scores >= threshold, prevalences)}
        for target, threshold in thresholds.items()
    }
    return result


def evaluate_subset(probs, labels, class_names, val_thresholds, args, rng) -> dict:
    ece, bins = expected_calibration_error(probs, labels)
    return {
        "argmax": argmax_metrics(probs, labels, class_names),
        "binary": {
            task: binary_task_metrics(probs, labels, class_names, task, val_thresholds[task], args, rng)
            for task in BINARY_TASKS
        },
        "calibration": {"ece_top1": ece, "bins": bins},
        "uncertainty_flag": uncertainty_flag_metrics(probs, labels, class_names, args),
    }


# --------------------------------------------------------------------------
# Plots and printing
# --------------------------------------------------------------------------


def plot_roc(curves: dict[str, tuple], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(6, 6))
    for name, (y_true, scores) in curves.items():
        if y_true.min() == y_true.max():
            continue
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax.plot(fpr, tpr, label=f"{name} (n={len(y_true)})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.axhline(0.8, color="grey", linewidth=0.6, linestyle=":")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(bins: list[dict], ece: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-")
    ax.set_xlabel("top-1 confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability, original test (ECE={ece:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_ci(ci: list[float] | None) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"


def print_subset(name: str, result: dict) -> None:
    a = result["argmax"]
    print(f"\n=== {name} (n={a['n']}) ===")
    print(
        f"accuracy {a['accuracy']:.3f} {fmt_ci(a['accuracy_ci95'])} | balanced acc {a['balanced_accuracy']:.3f} "
        f"| macro F1 {a['macro_f1']:.3f} | mel recall {a['recall_per_class'].get('melanoma', float('nan')):.3f} "
        f"{fmt_ci(a['melanoma_recall_ci95'])} | mel->nev {a['mel_to_nev']} | nev->mel {a['nev_to_mel']}"
    )
    for task, metrics in result["binary"].items():
        head = f"  [{task}] pos={metrics['n_positive']} neg={metrics['n_negative']}"
        if "auroc" not in metrics:
            print(f"{head} {metrics.get('note', '')}")
            continue
        rule = metrics["current_rule_argmax"]
        print(
            f"{head} AUROC {metrics['auroc']:.3f} {fmt_ci(metrics['auroc_ci95'])} | "
            f"pAUC {metrics['pauc']:.3f}/{metrics['pauc_max']:.1f} {fmt_ci(metrics['pauc_ci95'])} | "
            f"argmax rule: sens {rule['sensitivity']:.3f} spec {rule['specificity']:.3f}"
        )
        for target, op in metrics["operating_points_val_thresholds"].items():
            print(
                f"      target sens {target} (thr {op['threshold']:.3f}): sens {op['sensitivity']:.3f} "
                f"spec {op['specificity']:.3f} | {op['false_alarms_per_100_benign']} false alarms/100 benign | "
                f"benign per detected cancer {op['benign_flagged_per_detected_cancer_at_prevalence']}"
            )
    u = result["uncertainty_flag"]
    print(
        f"  calibration ECE {result['calibration']['ece_top1']:.3f} | uncertainty flag fires on "
        f"{u['flag_rate']:.1%}, acc unflagged {u['accuracy_unflagged']} vs flagged {u['accuracy_flagged']} | "
        f"missed cancers flagged {u['missed_cancers_flagged']}/{u['missed_cancers_total']}"
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "balanced_yolo_cls"
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else workdir / "raw"
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export" / "clinical_metrics"
    backend_dir = Path(args.backend_dir).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)

    ensure_python_packages(args.no_install)

    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ensure_dataset(data_dir, raw_dir, args)

    device = args.device if torch.cuda.is_available() else "cpu"
    b3_path = resolve_checkpoint(args.b3_path, "best_efficientnet_b3.pt", workdir, backend_dir)
    convnext_path = resolve_checkpoint(args.convnext_path, "best_convnext_tiny.pt", workdir, backend_dir)
    b3, b3_classes, b3_backbone, b3_imgsz = load_checkpoint_model(b3_path)
    convnext, cx_classes, cx_backbone, cx_imgsz = load_checkpoint_model(convnext_path)
    if b3_classes != cx_classes:
        raise RuntimeError(f"Class order mismatch: {b3_classes} vs {cx_classes}")
    class_names = list(b3_classes)
    print(f"Models: {b3_backbone} ({b3_path.name}) + {cx_backbone} ({convnext_path.name}), weight {args.ensemble_weight}")

    models = [(b3, b3_imgsz), (convnext, cx_imgsz)]
    val_probs, val_labels, _ = ensemble_predictions(models, data_dir, "val", args, device)
    test_probs, test_labels, test_stems = ensemble_predictions(models, data_dir, "test", args, device)

    # Guard: the checkpoints must belong to this split.
    test_accuracy = float((test_probs.argmax(axis=1) == test_labels).mean())
    baseline_ok = abs(test_accuracy - BASELINE_ACCURACY) <= BASELINE_TOLERANCE
    print(f"\nBaseline check: test accuracy {test_accuracy:.4f} vs documented {BASELINE_ACCURACY}")
    if not baseline_ok:
        print(
            "WARNING: accuracy differs from the documented baseline by more than "
            f"{BASELINE_TOLERANCE:.0%}. The checkpoints may not match this split; treat everything below with caution."
        )

    # Thresholds for target sensitivities come from VAL, then get applied to test.
    targets = [float(t) for t in args.target_sensitivities.split(",") if t.strip()]
    val_thresholds: dict[str, dict[float, float]] = {}
    for task, positives in BINARY_TASKS.items():
        idx = [class_names.index(c) for c in positives]
        y_val = np.isin(val_labels, idx).astype(int)
        s_val = val_probs[:, idx].sum(axis=1)
        val_thresholds[task] = {t: threshold_for_sensitivity(y_val, s_val, t) for t in targets}

    stems = np.array(test_stems)
    smartphone = np.char.startswith(stems.astype(str), SMARTPHONE_PREFIX)
    masks: dict[str, np.ndarray] = {
        "original_test/all": np.ones(len(stems), dtype=bool),
        "original_test/dermoscopy": ~smartphone,
        "original_test/smartphone": smartphone,
    }

    # Lesion-clean subset: test images whose lesion has no photo in train or val.
    leakage: dict = {}
    if not args.skip_download:
        try:
            ensure_raw_datasets(raw_dir, skip_download=False)
        except Exception as error:  # noqa: BLE001 -- keep the rest of the run useful
            print(f"WARNING: could not fetch raw metadata ({error}).")
    lookup = build_lesion_lookup(raw_dir)
    if lookup is not None:
        seen_groups = {group_of(s, lookup) for s in split_stems(data_dir, "train") | split_stems(data_dir, "val")}
        clean_mask = np.array([group_of(s, lookup) not in seen_groups for s in test_stems])
        masks["lesion_clean_test/all"] = clean_mask
        masks["lesion_clean_test/dermoscopy"] = clean_mask & ~smartphone
        masks["lesion_clean_test/smartphone"] = clean_mask & smartphone
        leakage["original_test_images_with_lesion_in_train_or_val"] = {
            class_names[i]: f"{int((~clean_mask & (test_labels == i)).sum())}/{int((test_labels == i).sum())}"
            for i in range(len(class_names))
        }
        print("\nOriginal test images whose lesion also has a photo in train/val, per class:")
        print(json.dumps(leakage["original_test_images_with_lesion_in_train_or_val"], indent=2))

    if args.lesion_safe_dir:
        safe_dir = Path(args.lesion_safe_dir).resolve()
        production_train = split_stems(data_dir, "train")
        overlap = {}
        for class_name in APP_CLASSES:
            class_dir = safe_dir / "test" / class_name
            stems_in_class = {p.stem for p in class_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
            overlap[class_name] = f"{len(stems_in_class & production_train)}/{len(stems_in_class)}"
        leakage["earlier_audit_test_images_in_production_train"] = overlap
        print("\nEarlier lesion-safe audit: test images that were in the production TRAIN split, per class:")
        print(json.dumps(overlap, indent=2))

    results: dict = {}
    for name, mask in masks.items():
        if mask.sum() == 0:
            continue
        results[name] = evaluate_subset(test_probs[mask], test_labels[mask], class_names, val_thresholds, args, rng)
        print_subset(name, results[name])

    malignant_idx = [class_names.index(c) for c in BINARY_TASKS["malignant"]]
    y_malignant = np.isin(test_labels, malignant_idx).astype(int)
    s_malignant = test_probs[:, malignant_idx].sum(axis=1)
    plot_roc(
        {name.split("/")[1]: (y_malignant[mask], s_malignant[mask]) for name, mask in masks.items() if name.startswith("original_test")},
        "Malignant (melanoma + BCC) vs rest, original test",
        export_dir / "roc_malignant_by_modality.png",
    )
    calibration = results["original_test/all"]["calibration"]
    plot_reliability(calibration["bins"], calibration["ece_top1"], export_dir / "reliability_original_test.png")

    summary = {
        "models": {"b3": str(b3_path), "convnext": str(convnext_path), "convnext_weight": args.ensemble_weight},
        "baseline_check": {"test_accuracy": test_accuracy, "documented": BASELINE_ACCURACY, "ok": baseline_ok},
        "val_thresholds": {task: {f"{t:g}": thr for t, thr in th.items()} for task, th in val_thresholds.items()},
        "leakage": leakage,
        "results": results,
    }
    summary_path = export_dir / "clinical_metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {summary_path}")
    print(f"Plots: {export_dir / 'roc_malignant_by_modality.png'}, {export_dir / 'reliability_original_test.png'}")


if __name__ == "__main__":
    main()
