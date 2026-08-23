"""Distill the B3+B5 ensemble (TODO.md, "Temperature scaling + ensemble B3+B5")
into a single EfficientNet student, so production can serve ensemble-level
quality without loading two checkpoints at once.

Fully self-contained: paste this whole file into a single Colab cell and run
it, same convention as the other train_*_colab.py / calibrate_*_colab.py
scripts. It does NOT import from those other files at runtime -- the
dataset-building and checkpoint-loading code below is duplicated on purpose
(paste-into-one-cell usage, not multi-file upload).

Usage (Colab): run the Kaggle-credentials cell and the Drive-mount cell from
snippet_kaggle_and_drive.txt FIRST (separate cells, as always), then paste
this whole file into its own cell and call:

    sys.argv = ["distill_ensemble_efficientnet_colab.py",
                "--workdir", "/content/drive/MyDrive/dermavision_cls_repair"]
    main()

Requires best_efficientnet_b3.pt and best_efficientnet_b5.pt already trained
(train_efficientnet_cls_colab.py) and present under --export-dir -- these are
the frozen "teachers". Output goes to a SEPARATE file: by default exports
best_efficientnet_b5_distilled.pt / test_metrics_efficientnet_b5_distilled.json
(--run-tag), so this never overwrites best_efficientnet_b5.pt or either
teacher checkpoint.

How it works:
1) Load both teacher checkpoints (frozen, eval-only) and run them once over
   the TRAIN split (no augmentation) to precompute each image's ensemble soft
   label: weight_b3 * softmax(B3(x)) + weight_b5 * softmax(B5(x)), matching
   EnsembleClassifierBackend in backend/main.py exactly (same default
   weights, 0.7/0.3). Teachers are then freed from GPU memory -- the rest of
   the run only needs the student.
2) Train a single EfficientNet student (default: B5, imgsz=224, matching the
   ORIGINAL B5 baseline recipe in TODO.md on every axis except this) against
   a combined loss: alpha * KL(teacher_probs || student_probs) +
   (1 - alpha) * CrossEntropy(student, true_label). The idea is the student
   learns to mimic the ensemble's smoothed decision boundary (which already
   beat both models individually on the melanoma/nevus confusion, see
   TODO.md), not just the ensemble's top-1 label.
3) Deliberately does NOT stack the imgsz=320/focal-loss change or the
   class-weight-power softening from train_efficientnet_cls_colab.py -- both
   were already tried on their own and made melanoma/nevus confusion worse
   (TODO.md, 2026-08-23). This script isolates distillation as the only new
   variable versus the original B5 baseline.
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

_DEFAULT_BATCH_BY_BACKBONE = {
    "efficientnet_b0": 256,
    "efficientnet_b3": 64,
    "efficientnet_b5": 24,
}


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    source: str
    key: str


def parse_args() -> argparse.Namespace:
    if "__file__" in globals():
        default_backend = Path(__file__).resolve().parents[1]
    else:
        default_backend = Path.cwd()
    parser = argparse.ArgumentParser(
        description="Distill the B3+B5 ensemble into a single EfficientNet student, so "
        "production doesn't need to keep two checkpoints loaded to get ensemble-level quality."
    )
    parser.add_argument("--workdir", default="/content/dermavision_cls_repair")
    parser.add_argument("--data-dir", default=None, help="Dataset dir. Default: <workdir>/balanced_yolo_cls")
    parser.add_argument("--backend-dir", default=str(default_backend))
    parser.add_argument("--export-dir", default=None, help="Default: <workdir>/export")

    parser.add_argument(
        "--teacher-model-paths",
        default="best_efficientnet_b3.pt,best_efficientnet_b5.pt",
        help="Comma-separated teacher checkpoints (relative paths resolved against --export-dir).",
    )
    parser.add_argument(
        "--teacher-weights",
        default="0.7,0.3",
        help="Comma-separated blend weights, same order as --teacher-model-paths. Matches the "
        "production ensemble default (backend/main.py DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS) "
        "and the best measured sweep point (ensemble_w0.3, see TODO.md).",
    )
    parser.add_argument(
        "--teacher-batch",
        type=int,
        default=64,
        help="Batch size for the one-off, gradient-free teacher precompute pass (can be larger "
        "than the student's training batch since no activations need to be kept for backward).",
    )

    parser.add_argument(
        "--student-backbone",
        default="efficientnet_b5",
        choices=["efficientnet_b0", "efficientnet_b3", "efficientnet_b5"],
    )
    # 224, not the 320 now used in train_efficientnet_cls_colab.py -- this script
    # isolates the effect of distillation itself, so it deliberately matches the
    # ORIGINAL B5 baseline recipe (TODO.md) on every other axis.
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    # Matches the ORIGINAL B5 run's raw inverse-frequency weighting (power=1.0),
    # NOT the softened power=0.5 default in train_efficientnet_cls_colab.py --
    # that softening was already tried on its own and made melanoma/nevus
    # confusion worse (TODO.md, 2026-08-23), so it's deliberately excluded here
    # to keep this a clean, single-variable test of distillation alone.
    parser.add_argument("--class-weight-power", type=float, default=1.0)
    parser.add_argument("--class-weight-max-ratio", type=float, default=None)

    # Total loss = distill_alpha * KL(teacher_probs || student_probs)
    #            + (1 - distill_alpha) * CrossEntropy(student, true_label)
    parser.add_argument("--distill-alpha", type=float, default=0.7)
    # 1.0 = student targets the ensemble's actual output probabilities as-is
    # (most faithful to what production serves). >1.0 softens the teacher
    # distribution further before computing KL, which can ease optimization
    # but is an approximation here: we only have the ensemble's final
    # probabilities (already averaged across two models), not shared
    # pre-softmax logits, so "temperature" is applied as power-scaling on the
    # probabilities rather than the textbook logits/T formulation.
    parser.add_argument("--distill-temperature", type=float, default=1.0)

    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")

    # Dataset-build params, only used if balanced_yolo_cls doesn't exist yet at --workdir.
    # Must match the values used for the B3/B5 teacher training runs, or the
    # split (and therefore the comparison) won't be identical.
    parser.add_argument("--target-train-per-class", type=int, default=3000)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    parser.add_argument("--max-test-per-class", type=int, default=200)
    parser.add_argument("--resize-to", type=int, default=320)
    parser.add_argument("--skip-download", action="store_true")

    # Appended to exported weights/metrics filenames, so this run never
    # overwrites best_efficientnet_b5.pt or either teacher checkpoint it
    # depends on (see TODO.md's B3 checkpoint mismatch, caused by exactly
    # that kind of silent overwrite).
    parser.add_argument("--run-tag", default="distilled")

    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime arguments: {' '.join(unknown)}")
    return args


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_python_packages(no_install: bool) -> None:
    if no_install:
        return
    packages = ["timm", "scikit-learn", "pillow", "torch", "torchvision", "kaggle", "pandas", "tqdm"]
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


def find_first(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Cannot find any of {names} under {root}")


def image_index(root: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            indexed.setdefault(path.stem, path)
    return indexed


def collect_ham10000(root: Path) -> list[Sample]:
    import pandas as pd

    metadata = find_first(root, ("HAM10000_metadata.csv", "ham10000_metadata.csv"))
    images = image_index(root)
    df = pd.read_csv(metadata)

    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        dx = str(getattr(row, "dx", "")).strip().lower()
        image_id = str(getattr(row, "image_id", "")).strip()
        class_name = HAM_DX_MAP.get(dx)
        path = images.get(image_id)
        if class_name and path:
            samples.append(Sample(path=path, class_name=class_name, source="ham10000", key=f"ham10000:{image_id}"))
    return samples


def collect_isic2019_from_csv(root: Path) -> list[Sample]:
    import pandas as pd

    candidates = sorted(root.rglob("*GroundTruth*.csv")) + sorted(root.rglob("*groundtruth*.csv"))
    if not candidates:
        return []

    csv_path = candidates[0]
    images = image_index(root)
    df = pd.read_csv(csv_path)

    image_column = None
    for candidate in ("image", "image_id", "Image", "ID"):
        if candidate in df.columns:
            image_column = candidate
            break
    if image_column is None:
        return []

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

        class_name = ISIC_COLUMN_MAP[best_column]
        path = images.get(image_id)
        if path:
            samples.append(Sample(path=path, class_name=class_name, source="isic2019", key=f"isic2019:{image_id}"))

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
    images = image_index(root)
    df = pd.read_csv(metadata)

    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        diagnostic = str(getattr(row, "diagnostic", "")).strip().upper()
        image_id = str(getattr(row, "img_id", "")).strip()
        class_name = PAD_UFES_DIAGNOSTIC_MAP.get(diagnostic)
        path = images.get(Path(image_id).stem)
        if class_name and path:
            samples.append(
                Sample(path=path, class_name=class_name, source="pad_ufes20", key=f"pad_ufes20:{image_id}")
            )
    return samples


def dedupe_samples(samples: list[Sample]) -> list[Sample]:
    deduped: dict[tuple[str, str], Sample] = {}
    source_priority = {"isic2019": 0, "pad_ufes20": 1, "ham10000": 2}
    for sample in samples:
        key = (sample.path.stem, sample.class_name)
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = sample
            continue
        if source_priority[sample.source] < source_priority[existing.source]:
            deduped[key] = sample
    return list(deduped.values())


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

    val = shuffled[:val_n]
    test = shuffled[val_n : val_n + test_n]
    train = shuffled[val_n + test_n :]
    return train, val, test


def copy_sample(sample: Sample, destination_dir: Path, resize_to: int, suffix: str = "") -> None:
    from PIL import Image

    destination_dir.mkdir(parents=True, exist_ok=True)
    dst_name = f"{sample.path.stem}{suffix}.jpg"

    with Image.open(sample.path) as img:
        img = img.convert("RGB")
        if max(img.size) > resize_to:
            img.thumbnail((resize_to, resize_to), Image.LANCZOS)
        img.save(destination_dir / dst_name, "JPEG", quality=90)


def build_dataset(
    samples: list[Sample],
    output_dir: Path,
    target_train_per_class: int,
    max_val_per_class: int,
    max_test_per_class: int,
    seed: int,
    resize_to: int,
) -> None:
    from PIL import Image
    from tqdm import tqdm

    if output_dir.exists():
        shutil.rmtree(output_dir)

    rng = random.Random(seed)
    by_class = {class_name: [] for class_name in APP_CLASSES}
    for sample in samples:
        by_class[sample.class_name].append(sample)

    manifest: dict[str, dict[str, int]] = {}

    for class_name in APP_CLASSES:
        class_samples = by_class[class_name]
        if not class_samples:
            raise RuntimeError(f"No samples for class: {class_name}")

        train, val, test = split_class_samples(
            class_samples, max_val=max_val_per_class, max_test=max_test_per_class, rng=rng
        )

        for split_name, split_samples in (("val", val), ("test", test)):
            for sample in tqdm(split_samples, desc=f"Copy {split_name}/{class_name}", leave=False):
                copy_sample(sample, output_dir / split_name / class_name, resize_to=resize_to)

        selected_train = train[:target_train_per_class] if len(train) > target_train_per_class else train[:]
        for sample in tqdm(selected_train, desc=f"Copy train/{class_name}", leave=False):
            copy_sample(sample, output_dir / "train" / class_name, resize_to=resize_to)

        manifest[class_name] = {
            "raw_total": len(class_samples),
            "train_written": len(selected_train),
            "val_written": len(val),
            "test_written": len(test),
        }

    sample_image = next(
        path
        for path in (output_dir / "train").rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    Image.open(sample_image).verify()

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print("\nDataset manifest:")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def ensure_dataset(data_dir: Path, workdir: Path, args: argparse.Namespace) -> None:
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir() and (data_dir / "test").is_dir():
        print(f"Dataset already present at {data_dir}, skipping build (reusing existing split).")
        return

    print(f"No dataset at {data_dir}, downloading sources and building it now...")
    raw_dir = workdir / "raw"
    ham_dir = raw_dir / "ham10000"
    isic_dir = raw_dir / "isic2019"
    pad_ufes_dir = raw_dir / "pad_ufes20"

    ensure_kaggle_token()

    if not args.skip_download:
        download_kaggle_dataset(HAM10000_SLUG, ham_dir, "HAM10000_metadata.csv")
        download_kaggle_dataset(ISIC_2019_SLUG, isic_dir, "*GroundTruth*.csv")
        download_kaggle_dataset(PAD_UFES_SLUG, pad_ufes_dir, "metadata.csv")

    ham_samples = collect_ham10000(ham_dir)
    isic_samples = collect_isic2019(isic_dir)
    pad_ufes_samples = collect_pad_ufes20(pad_ufes_dir)
    all_samples = dedupe_samples(ham_samples + isic_samples + pad_ufes_samples)

    print(f"HAM10000 samples: {len(ham_samples)}")
    print(f"ISIC 2019 samples: {len(isic_samples)}")
    print(f"PAD-UFES-20 samples: {len(pad_ufes_samples)}")
    print(f"Combined deduped samples: {len(all_samples)}")

    build_dataset(
        samples=all_samples,
        output_dir=data_dir,
        target_train_per_class=args.target_train_per_class,
        max_val_per_class=args.max_val_per_class,
        max_test_per_class=args.max_test_per_class,
        seed=args.seed,
        resize_to=args.resize_to,
    )


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_eval_loader(data_dir: Path, split: str, imgsz: int, batch: int, workers: int):
    """val/test/train without augmentation -- used both for the teacher precompute
    pass (over train/) and for the student's val/test evaluation."""
    import torch
    from torchvision import datasets, transforms

    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"No {split}/ split at {data_dir}")

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )

    dataset = datasets.ImageFolder(split_dir, transform=eval_transform)
    expected = sorted(APP_CLASSES)
    if dataset.classes != expected:
        raise RuntimeError(f"Unexpected class folders: {dataset.classes}, expected {expected}")

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )
    return loader, dataset.classes


def build_student_train_loader(data_dir: Path, imgsz: int, batch: int, workers: int):
    """Same augmentation as train_efficientnet_cls_colab.py, but each batch also
    carries the dataset index, so the caller can look up that image's
    precomputed teacher soft label (see precompute_teacher_probs) regardless
    of shuffling."""
    import torch
    from torchvision import datasets, transforms

    class IndexedImageFolder(datasets.ImageFolder):
        def __getitem__(self, index):
            image, label = super().__getitem__(index)
            return image, label, index

    train_dir = data_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"No train/ split at {data_dir}")

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(imgsz, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )

    train_set = IndexedImageFolder(train_dir, transform=train_transform)
    expected = sorted(APP_CLASSES)
    if train_set.classes != expected:
        raise RuntimeError(f"Unexpected class folders: {train_set.classes}, expected {expected}")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True
    )
    return train_loader, train_set.classes


def load_checkpoint_model(path: Path):
    import timm
    import torch

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train it first with train_efficientnet_cls_colab.py, "
            "or pass the right --teacher-model-paths."
        )
    checkpoint = torch.load(path, map_location="cpu")
    classes: list[str] = checkpoint["classes"]
    backbone = checkpoint.get("backbone", "efficientnet_b3")
    imgsz = checkpoint.get("imgsz", 224)

    model = timm.create_model(backbone, pretrained=False, num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes, backbone, imgsz


def precompute_teacher_probs(
    teacher_specs: list[tuple[object, float, int]],
    class_names: list[str],
    data_dir: Path,
    split: str,
    batch: int,
    workers: int,
    device: str,
):
    """Runs each (frozen) teacher once over `split`, in a fixed (shuffle=False)
    order, and returns weight_1*softmax(teacher_1) + weight_2*softmax(teacher_2)
    + ... aligned to that split's ImageFolder index order -- the same order
    build_student_train_loader's IndexedImageFolder uses for the train split,
    since torchvision.datasets.ImageFolder always lists samples in the same
    deterministic (sorted) order regardless of transform."""
    import torch

    print(f"\nPrecomputing teacher soft labels on {split}/ ({len(teacher_specs)} teacher(s))...")
    combined_probs = None
    reference_labels = None

    for model, weight, imgsz in teacher_specs:
        loader, classes = build_eval_loader(data_dir, split, imgsz, batch, workers)
        if list(classes) != class_names:
            raise RuntimeError(f"Teacher class order mismatch: {classes} vs {class_names}")

        model = model.to(device)
        model.eval()
        all_probs = []
        all_labels = []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                probs = torch.softmax(model(images), dim=1)
                all_probs.append(probs.cpu())
                all_labels.append(labels)
        probs_tensor = torch.cat(all_probs)
        labels_tensor = torch.cat(all_labels)
        model.to("cpu")

        if reference_labels is None:
            reference_labels = labels_tensor
        elif not torch.equal(reference_labels, labels_tensor):
            raise RuntimeError(
                "Teacher label order mismatch -- dataset split isn't lining up positionally "
                "between teacher checkpoints. Re-check --data-dir / --seed."
            )

        weighted = weight * probs_tensor
        combined_probs = weighted if combined_probs is None else combined_probs + weighted

    return combined_probs, reference_labels


def compute_class_weights(class_counts: list[int], power: float, max_ratio: float | None) -> list[float]:
    total_train = sum(class_counts)
    num_classes = len(class_counts)
    raw_weights = [total_train / (num_classes * count) for count in class_counts]
    weights = [weight**power for weight in raw_weights]

    if max_ratio is not None:
        min_weight = min(weights)
        cap = min_weight * max_ratio
        weights = [min(weight, cap) for weight in weights]

    return weights


def build_model(backbone: str, num_classes: int, dropout: float):
    import timm

    return timm.create_model(backbone, pretrained=True, num_classes=num_classes, drop_rate=dropout)


def distillation_loss(student_logits, hard_labels, teacher_probs_batch, alpha: float, temperature: float, class_weight_tensor):
    import torch.nn.functional as F

    student_log_probs = F.log_softmax(student_logits, dim=1)
    if temperature != 1.0:
        teacher_target = teacher_probs_batch.clamp_min(1e-8).pow(1.0 / temperature)
        teacher_target = teacher_target / teacher_target.sum(dim=1, keepdim=True)
    else:
        teacher_target = teacher_probs_batch
    kd_loss = F.kl_div(student_log_probs, teacher_target, reduction="batchmean")
    ce_loss = F.cross_entropy(student_logits, hard_labels, weight=class_weight_tensor, label_smoothing=0.1)
    return alpha * kd_loss + (1 - alpha) * ce_loss


def run_epoch_distill(model, loader, device, teacher_probs, class_weight_tensor, alpha, temperature, optimizer, scaler):
    import torch

    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels, indices in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        teacher_batch = teacher_probs[indices].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                loss = distillation_loss(outputs, labels, teacher_batch, alpha, temperature, class_weight_tensor)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = distillation_loss(outputs, labels, teacher_batch, alpha, temperature, class_weight_tensor)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def run_epoch_eval(model, loader, device, criterion):
    import torch

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train_student(
    model,
    train_loader,
    val_loader,
    teacher_probs,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    class_weights: list[float] | None,
    distill_alpha: float,
    distill_temperature: float,
) -> dict:
    import copy

    import torch

    model = model.to(device)
    weight_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    )
    # Validation uses plain (non-distillation) cross-entropy against the true
    # labels, same as every earlier script in this project -- keeps val_acc
    # comparable across experiments and is what early stopping/checkpoint
    # selection is based on.
    val_criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler() if device.startswith("cuda") else None

    best_val_acc = 0.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch_distill(
            model, train_loader, device, teacher_probs, weight_tensor, distill_alpha, distill_temperature, optimizer, scaler
        )
        val_loss, val_acc = run_epoch_eval(model, val_loader, device, val_criterion)
        scheduler.step()

        print(
            f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"best_val_acc": best_val_acc}


def evaluate_on_test(model, test_loader, class_names: list[str], device: str, report_path: Path) -> None:
    import torch
    from sklearn.metrics import classification_report, confusion_matrix

    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_true.extend(class_names[i] for i in labels.tolist())
            y_pred.extend(class_names[i] for i in preds)

    report_dict = classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=class_names, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "n_test_samples": len(y_true),
                "classification_report": report_dict,
                "confusion_matrix": matrix.tolist(),
                "class_order": class_names,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Test set evaluation (distilled student) ===")
    print(f"n = {len(y_true)}")
    print(report_text)
    print(f"Full report saved to: {report_path}")


def main() -> None:
    args = parse_args()
    if args.batch is None:
        args.batch = _DEFAULT_BATCH_BY_BACKBONE[args.student_backbone]
        print(f"--batch not set, defaulting to {args.batch} for {args.student_backbone}")

    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "balanced_yolo_cls"
    backend_dir = Path(args.backend_dir).resolve()
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export"

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    ensure_dataset(data_dir=data_dir, workdir=workdir, args=args)

    import torch

    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"CUDA not available, falling back to device={device}")

    teacher_raw_paths = [p.strip() for p in args.teacher_model_paths.split(",") if p.strip()]
    teacher_weights = [float(w.strip()) for w in args.teacher_weights.split(",") if w.strip()]
    if len(teacher_raw_paths) != len(teacher_weights):
        raise ValueError("--teacher-model-paths and --teacher-weights must have the same length")

    teacher_specs: list[tuple[object, float, int]] = []
    class_names: list[str] | None = None
    for raw_path, weight in zip(teacher_raw_paths, teacher_weights):
        path = Path(raw_path)
        if not path.is_absolute():
            path = export_dir / raw_path
        model, classes, backbone, imgsz = load_checkpoint_model(path)
        if class_names is None:
            class_names = list(classes)
        elif class_names != list(classes):
            raise RuntimeError(f"Class order mismatch between teacher checkpoints: {class_names} vs {classes}")
        print(f"Loaded teacher: {backbone} from {path} (imgsz={imgsz}, weight={weight})")
        teacher_specs.append((model, weight, imgsz))

    print(f"Classes ({len(class_names)}): {class_names}")

    teacher_probs, teacher_labels = precompute_teacher_probs(
        teacher_specs=teacher_specs,
        class_names=class_names,
        data_dir=data_dir,
        split="train",
        batch=args.teacher_batch,
        workers=args.workers,
        device=device,
    )
    print(f"Precomputed teacher soft labels for {teacher_probs.shape[0]} train images.")

    # Teachers are frozen and only needed for the precompute pass above --
    # free their GPU memory before training the student, since B3+B5+student
    # loaded simultaneously would risk OOM on typical Colab GPUs.
    for teacher_model, _weight, _imgsz in teacher_specs:
        teacher_model.to("cpu")
    del teacher_specs
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    class_counts = torch.bincount(teacher_labels, minlength=len(class_names)).tolist()
    print(f"Train samples per class: {dict(zip(class_names, class_counts))}")

    class_weights = compute_class_weights(
        class_counts, power=args.class_weight_power, max_ratio=args.class_weight_max_ratio
    )
    print(f"Class weights: {dict(zip(class_names, (round(w, 3) for w in class_weights)))}")

    train_loader, train_classes = build_student_train_loader(
        data_dir=data_dir, imgsz=args.imgsz, batch=args.batch, workers=args.workers
    )
    if list(train_classes) != class_names:
        raise RuntimeError(f"Student train split class order mismatch: {train_classes} vs {class_names}")
    val_loader, _ = build_eval_loader(data_dir, "val", args.imgsz, args.batch, args.workers)
    test_loader, _ = build_eval_loader(data_dir, "test", args.imgsz, args.batch, args.workers)

    model = build_model(args.student_backbone, num_classes=len(class_names), dropout=args.dropout)

    train_student(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        teacher_probs=teacher_probs,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        class_weights=class_weights,
        distill_alpha=args.distill_alpha,
        distill_temperature=args.distill_temperature,
    )

    export_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    weights_filename = f"best_{args.student_backbone}{tag_suffix}.pt"
    weights_path = export_dir / weights_filename
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": class_names,
            "backbone": args.student_backbone,
            "imgsz": args.imgsz,
            "distillation": {
                "teacher_model_paths": teacher_raw_paths,
                "teacher_weights": teacher_weights,
                "distill_alpha": args.distill_alpha,
                "distill_temperature": args.distill_temperature,
            },
        },
        weights_path,
    )
    print(f"Exported weights: {weights_path}")

    backend_dir.mkdir(parents=True, exist_ok=True)
    backend_copy_path = backend_dir / weights_filename
    shutil.copy2(weights_path, backend_copy_path)
    print(f"Backend copy: {backend_copy_path}")

    evaluate_on_test(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        device=device,
        report_path=export_dir / f"test_metrics_{args.student_backbone}{tag_suffix}.json",
    )


if __name__ == "__main__":
    main()
