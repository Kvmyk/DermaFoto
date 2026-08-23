"""Train an EfficientNet Stage B classifier on the same split/taxonomy as
train_balanced_ham_isic_colab.py, so the comparison against the recorded YOLO
baselines (YOLOv8n-cls, YOLO26n-cls) is fair.

Fully self-contained: paste this whole file into a single Colab cell and run it,
same as train_balanced_ham_isic_colab.py. It does NOT import or depend on that
other file at runtime (dataset-building code is duplicated here on purpose, since
Colab usage is "paste this one file into one cell", not "upload multiple files").

What it does:
1) Downloads HAM10000 + ISIC 2019 + PAD-UFES-20 from Kaggle and builds the same
   balanced ImageFolder-style dataset (train/val/test, one subfolder per class,
   same seed/split logic) as train_balanced_ham_isic_colab.py, under
   `balanced_yolo_cls`. Skipped automatically if that dataset already exists at
   --workdir (e.g. built by an earlier run, persisted on Drive).
2) Fine-tunes an EfficientNet (timm), default efficientnet_b3 (also supports
   efficientnet_b0 and efficientnet_b5 via --backbone).
3) Evaluates on the held-out test split, same metrics/format as the YOLO
   script's test_metrics.json (accuracy, per-class precision/recall/F1,
   confusion matrix), so results are directly comparable.
4) Exports the trained weights (.pt state_dict).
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
        description="Download HAM10000 + ISIC 2019 + PAD-UFES-20, build the balanced "
        "dataset, fine-tune EfficientNet, evaluate on the held-out test split."
    )
    parser.add_argument("--workdir", default="/content/dermavision_cls_repair")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Dataset dir (train/val/test subfolders). Default: <workdir>/balanced_yolo_cls",
    )
    parser.add_argument("--backend-dir", default=str(default_backend))
    parser.add_argument(
        "--backbone",
        default="efficientnet_b5",
        choices=["efficientnet_b0", "efficientnet_b3", "efficientnet_b5"],
    )
    parser.add_argument("--epochs", type=int, default=30)
    # 320 (not 224) to match --resize-to below: the stored dataset images are
    # already saved at up to 320px, so training at 224 was silently downscaling
    # data that had already been collected at higher resolution. Raised for the
    # melanoma/nevus fine-grained confusion investigation (TODO.md).
    parser.add_argument("--imgsz", type=int, default=320)
    # Per-backbone activation memory scales roughly b0 < b3 < b5. Left unset
    # (None), the batch size is picked automatically below based on --backbone;
    # pass --batch explicitly to override.
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    # Class-weight softening (TODO.md, EfficientNet-B5 regression diagnosis
    # hypothesis #1): raw inverse-frequency weighting gave dermatofibroma/
    # vascular_lesion ~15x the weight of melanoma/nevus/bcc, which may have
    # destabilized early gradients and shifted the melanoma/nevus decision
    # boundary even though those two classes had equal weight. --class-weight-power
    # dampens the spread (1.0 = old raw inverse-frequency behavior, 0.5 = sqrt,
    # 0.0 = no weighting/uniform). --class-weight-max-ratio additionally hard-caps
    # the highest weight as a multiple of the lowest one (None = no cap).
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--class-weight-max-ratio", type=float, default=None)
    # Focal loss (Lin et al. 2017): down-weights already-easy examples so
    # gradient concentrates on hard ones (e.g. borderline melanoma/nevus
    # crops), independent of class frequency -- complements, not replaces,
    # the class weights above (used as focal loss's alpha).
    parser.add_argument("--loss", default="focal", choices=["ce", "focal"])
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    # Dataset-build params, only used if balanced_yolo_cls doesn't exist yet at --workdir.
    # Cap for classes with MORE real images than this (e.g. melanocytic_nevus);
    # classes with fewer keep all their real images uncapped, no duplication.
    # Raised from the old 1200 now that this is a pure cap, not a
    # duplicate-until-balanced target.
    parser.add_argument("--target-train-per-class", type=int, default=3000)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    parser.add_argument("--max-test-per-class", type=int, default=200)
    parser.add_argument("--resize-to", type=int, default=320)
    parser.add_argument("--skip-download", action="store_true")
    # Appended to exported weights/metrics filenames (best_<backbone><tag>.pt),
    # so re-running an experiment on the same backbone doesn't silently
    # overwrite a previous checkpoint -- see TODO.md's B3 checkpoint mismatch,
    # caused by exactly that.
    parser.add_argument("--run-tag", default=None)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime arguments: {' '.join(unknown)}")
    return args


_DEFAULT_BATCH_BY_BACKBONE = {
    "efficientnet_b0": 256,
    "efficientnet_b3": 64,
    "efficientnet_b5": 24,
}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_python_packages(no_install: bool) -> None:
    if no_install:
        return
    packages = [
        "timm",
        "scikit-learn",
        "pillow",
        "torch",
        "torchvision",
        "kaggle",
        "pandas",
        "tqdm",
    ]
    run([sys.executable, "-m", "pip", "install", "-q", *packages])


def ensure_kaggle_token() -> None:
    import os

    username = os.getenv("KAGGLE_USERNAME", "").strip()
    key = os.getenv("KAGGLE_KEY", "").strip()
    token_path = Path.home() / ".kaggle" / "kaggle.json"

    if username and key:
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(
            json.dumps({"username": username, "key": key}),
            encoding="utf-8",
        )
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
            samples.append(
                Sample(path=path, class_name=class_name, source="ham10000", key=f"ham10000:{image_id}")
            )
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
        class_scores = []
        for column in available_columns:
            value = float(getattr(row, column))
            class_scores.append((column, value))
        if not class_scores:
            continue

        best_column, best_score = max(class_scores, key=lambda item: item[1])
        if best_score <= 0:
            continue

        class_name = ISIC_COLUMN_MAP[best_column]
        path = images.get(image_id)
        if path:
            samples.append(
                Sample(path=path, class_name=class_name, source="isic2019", key=f"isic2019:{image_id}")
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
            samples.append(
                Sample(path=path, class_name=class_name, source="isic2019", key=f"isic2019:{path.stem}")
            )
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

        # Cap only trims classes that have MORE real images than the cap (e.g.
        # melanocytic_nevus). Classes with fewer real images than the cap keep
        # all of them, uncapped and un-duplicated — imbalance is handled by
        # class-weighted loss at train time instead of padding with literal
        # copies of the same image (which just teaches the model to
        # memorize duplicates rather than generalize).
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

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("\nDataset manifest:")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def ensure_dataset(data_dir: Path, workdir: Path, args: argparse.Namespace) -> None:
    if (data_dir / "train").is_dir():
        print(f"Dataset already present at {data_dir}, skipping build.")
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


def build_dataloaders(data_dir: Path, imgsz: int, batch: int, workers: int):
    import torch
    from torchvision import datasets, transforms

    if not (data_dir / "train").is_dir():
        raise FileNotFoundError(f"No dataset at {data_dir} even after build attempt.")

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
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )

    train_set = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_set = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    test_set = datasets.ImageFolder(data_dir / "test", transform=eval_transform)

    expected = sorted(APP_CLASSES)
    if train_set.classes != expected:
        raise RuntimeError(f"Unexpected class folders: {train_set.classes}, expected {expected}")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )

    class_counts = [0] * len(train_set.classes)
    for _, class_idx in train_set.samples:
        class_counts[class_idx] += 1
    print(f"Train samples per class (post-cap, no duplication): {dict(zip(train_set.classes, class_counts))}")

    return train_loader, val_loader, test_loader, train_set.classes, class_counts


def compute_class_weights(
    class_counts: list[int], power: float, max_ratio: float | None
) -> list[float]:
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


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    import torch

    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                if is_train:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                if is_train:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train_efficientnet(
    model,
    train_loader,
    val_loader,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    class_weights: list[float] | None = None,
    loss_fn: str = "focal",
    focal_gamma: float = 2.0,
) -> dict:
    import copy

    import torch
    import torch.nn.functional as F

    class FocalLoss(torch.nn.Module):
        def __init__(self, alpha, gamma: float, label_smoothing: float) -> None:
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.label_smoothing = label_smoothing

        def forward(self, inputs, targets):
            ce_loss = F.cross_entropy(
                inputs, targets, weight=self.alpha, label_smoothing=self.label_smoothing, reduction="none"
            )
            pt = torch.exp(-ce_loss)
            return ((1 - pt) ** self.gamma * ce_loss).mean()

    model = model.to(device)
    weight_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    )
    if loss_fn == "focal":
        criterion = FocalLoss(alpha=weight_tensor, gamma=focal_gamma, label_smoothing=0.1)
    else:
        criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler() if device.startswith("cuda") else None

    best_val_acc = 0.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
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

    print("\n=== Test set evaluation (EfficientNet vs YOLO baselines) ===")
    print(f"n = {len(y_true)}")
    print(report_text)
    print(f"Full report saved to: {report_path}")


def main() -> None:
    args = parse_args()
    if args.batch is None:
        base_batch = _DEFAULT_BATCH_BY_BACKBONE[args.backbone]
        # Base batch sizes above are tuned at imgsz=224; activation memory scales
        # roughly with pixel count, so scale batch down for larger inputs to
        # avoid OOM (e.g. b5 @ 320px: 24 -> 12).
        scale = (224 / args.imgsz) ** 2
        args.batch = max(4, round(base_batch * scale / 4) * 4)
        print(f"--batch not set, defaulting to {args.batch} for {args.backbone} at imgsz={args.imgsz}")
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "balanced_yolo_cls"
    backend_dir = Path(args.backend_dir).resolve()

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    ensure_dataset(data_dir=data_dir, workdir=workdir, args=args)

    import torch

    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"CUDA not available, falling back to device={device}")

    train_loader, val_loader, test_loader, class_names, class_counts = build_dataloaders(
        data_dir=data_dir, imgsz=args.imgsz, batch=args.batch, workers=args.workers
    )
    print(f"Classes ({len(class_names)}): {class_names}")

    # Inverse-frequency weighting: rarer classes (fewer real train images,
    # since we no longer duplicate them up to a target) get a proportionally
    # larger loss weight instead. --class-weight-power/--class-weight-max-ratio
    # soften the raw inverse-frequency spread (see TODO.md).
    class_weights = compute_class_weights(
        class_counts, power=args.class_weight_power, max_ratio=args.class_weight_max_ratio
    )
    print(f"Class weights: {dict(zip(class_names, (round(w, 3) for w in class_weights)))}")

    model = build_model(args.backbone, num_classes=len(class_names), dropout=args.dropout)

    train_efficientnet(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        class_weights=class_weights,
        loss_fn=args.loss,
        focal_gamma=args.focal_gamma,
    )

    export_dir = workdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    weights_filename = f"best_{args.backbone}{tag_suffix}.pt"
    weights_path = export_dir / weights_filename
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": class_names,
            "backbone": args.backbone,
            # imgsz the model was trained/evaluated at, so backend/main.py can build
            # a matching preprocessing pipeline without guessing.
            "imgsz": args.imgsz,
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
        report_path=export_dir / f"test_metrics_{args.backbone}{tag_suffix}.json",
    )


if __name__ == "__main__":
    main()
