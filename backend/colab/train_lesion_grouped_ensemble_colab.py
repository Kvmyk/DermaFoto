"""Retrain the Stage B ensemble (EfficientNet-B3 + ConvNeXt-Tiny) on a split
grouped by lesion_id, then evaluate it the clinical way and compare it
head-to-head with the production ensemble on images neither model has seen.

Why this exists (TODO.md, 2026-09-13): evaluate_clinical_metrics_colab.py
showed that 62% of the original test images share a lesion with train/val
and that this leakage inflated melanoma recall (78% on lesion-clean images vs
91% on leaked ones, Fisher p=0.035). The val split is leaky too, so it can't be
used to pick thresholds or calibrate. The fix is to never let photos of the
same lesion cross split boundaries. Only the split changes; each backbone keeps
its production recipe (see RECIPES below).

What it does, in one run (resumable: finished checkpoints are reused):
1) Downloads HAM10000 + ISIC 2019 + PAD-UFES-20 (same Kaggle sources), collects
   and dedupes samples exactly like the training scripts, and groups them by
   lesion: HAM10000 / ISIC 2019 lesion ids share one namespace (ISIC 2019
   contains HAM10000 under the same ids), PAD-UFES-20 has its own.
2) Builds `lesion_grouped_cls` (ImageFolder train/val/test, JPEG <= 320px)
   where every lesion lands in exactly one split, asserted before training.
   Val/test caps are 300 per class (was 200) for tighter confidence intervals.
3) Trains EfficientNet-B3 and ConvNeXt-Tiny, exports checkpoints in the format
   backend/main.py already loads, with a `_lesiongrouped` suffix so production
   files are never overwritten.
4) Evaluates the 0.5/0.5 ensemble on the clean test split: argmax metrics,
   AUROC and ISIC 2024 pAUC (malignant / needs_consultation / melanoma) with
   bootstrap CIs, dermoscopy vs smartphone breakdown, temperature scaling
   fitted on the clean val split, sensitivity-targeted thresholds picked on
   val, and uncertainty-flag efficacy before/after calibration.
5) Head-to-head: if the production checkpoints are available, both ensembles
   are scored on the "fair" subset of the new test split -- lesions that were
   in neither the new training data nor the production training data (the
   production split is replayed deterministically from the same code/seed,
   no files needed). Paired bootstrap gives CIs for the differences.

Caveat: the production B3 (2026-08-13) was trained on an older dataset build
(1200-per-class cap with duplicated images). The fair subset excludes lesions
from the 3000-cap production train selection, which contains that older
selection only if it was the first N of the same shuffle -- exact for
ConvNeXt, assumed for B3.

Expected Colab T4 time: dataset ~15-25 min (download + resize), B3 ~1-1.5 h,
ConvNeXt-Tiny ~1-1.5 h, evaluation ~5 min. Keep the dataset on local disk for
speed and put exports on Drive so checkpoints survive a disconnect:

    from google.colab import drive
    drive.mount('/content/drive')
    sys.argv = ["train_lesion_grouped_ensemble_colab.py",
                "--workdir", "/content/dermavision_lesion_grouped",
                "--export-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export",
                "--production-dir", "/content/drive/MyDrive/dermavision_cls_repair/export"]
    main()

After a disconnect, run the same cell again: finished checkpoints in
--export-dir are loaded instead of retrained (--retrain forces training).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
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

# Production recipes (TODO.md): ConvNeXt-Tiny exactly as deployed (single-phase,
# warmup, lr 1e-4); B3 with the current fixed dataset recipe shared with the
# original B5 baseline and ConvNeXt (224px, CE + label smoothing 0.1, raw
# inverse-frequency class weights, no duplication).
RECIPES = {
    "efficientnet_b3": {"imgsz": 224, "batch": 64, "lr": 3e-4, "warmup_epochs": 0},
    "convnext_tiny": {"imgsz": 224, "batch": 48, "lr": 1e-4, "warmup_epochs": 2},
}
SHARED_RECIPE = {
    "epochs": 30,
    "patience": 8,
    "weight_decay": 1e-4,
    "dropout": 0.2,
    "label_smoothing": 0.1,
    "class_weight_power": 1.0,
}

# Frontend risk tiers (frontend/lib/lesion-classes.ts).
BINARY_TASKS = {
    "malignant": ("melanoma", "basal_cell_carcinoma"),
    "needs_consultation": ("melanoma", "basal_cell_carcinoma", "actinic_keratoses"),
    "melanoma": ("melanoma",),
}

SMARTPHONE_PREFIX = "PAT_"

# The production split, replayed to know which lesions the production models saw.
PRODUCTION_SPLIT = {"seed": 42, "max_val": 200, "max_test": 200, "train_cap": 3000}


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    source: str
    key: str
    lesion_id: str = field(default="", compare=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain the Stage B ensemble on a lesion-grouped split and compare with production."
    )
    parser.add_argument("--workdir", default="/content/dermavision_lesion_grouped")
    parser.add_argument("--data-dir", default=None, help="Default: <workdir>/lesion_grouped_cls")
    parser.add_argument("--raw-dir", default=None, help="Default: <workdir>/raw")
    parser.add_argument("--export-dir", default=None, help="Default: <workdir>/export (use Drive to survive disconnects)")
    parser.add_argument(
        "--production-dir",
        default=None,
        help="Folder with production best_efficientnet_b3.pt + best_convnext_tiny.pt for the head-to-head. "
        "Omit to skip the comparison.",
    )
    parser.add_argument("--backbones", default="efficientnet_b3,convnext_tiny")
    parser.add_argument("--ensemble-weight", type=float, default=0.5, help="ConvNeXt weight (B3 = 1 - this).")
    parser.add_argument("--epochs", type=int, default=SHARED_RECIPE["epochs"])
    parser.add_argument("--retrain", action="store_true", help="Train even if a checkpoint already exists.")
    parser.add_argument("--target-train-per-class", type=int, default=3000)
    parser.add_argument("--max-val-per-class", type=int, default=300)
    parser.add_argument("--max-test-per-class", type=int, default=300)
    parser.add_argument("--resize-to", type=int, default=320)
    parser.add_argument("--target-sensitivities", default="0.90,0.95,0.98")
    parser.add_argument("--prevalences", default="0.01,0.05")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.65)
    parser.add_argument("--margin-threshold", type=float, default=0.1)
    parser.add_argument("--min-tpr", type=float, default=0.8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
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
        "kaggle", "pandas", "tqdm", "numpy",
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
# Sample collection (same order and dedupe as the training scripts)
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
                Sample(path, class_name, "pad_ufes20", f"pad_ufes20:{image_id}", clean(getattr(row, "lesion_id", "")))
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
            "WARNING: no ISIC 2019 lesion_id metadata found; ISIC-only images are grouped per image, "
            "so leakage among them is not ruled out."
        )
    return lookup


def group_of(stem: str, lookup: dict[str, str]) -> str:
    return lookup.get(stem, f"img:{stem}")


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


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


def build_lesion_grouped_dataset(
    samples: list[Sample], lookup: dict[str, str], output_dir: Path, args: argparse.Namespace
) -> None:
    from PIL import Image
    from tqdm import tqdm

    if output_dir.exists():
        shutil.rmtree(output_dir)

    # Assign whole lesion groups; a group's split is decided by its first class.
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(group_of(sample.path.stem, lookup), []).append(sample)

    rng = random.Random(args.seed)
    membership: dict[str, str] = {}
    manifest: dict[str, dict] = {}
    for class_name in APP_CLASSES:
        class_groups = [g for g in groups.values() if g[0].class_name == class_name]
        rng.shuffle(class_groups)
        n = sum(len(g) for g in class_groups)
        val_target = min(args.max_val_per_class, max(1, round(n * 0.10)))
        test_target = min(args.max_test_per_class, max(1, round(n * 0.10)))

        counts = {"val": 0, "test": 0, "train": 0}
        for group in class_groups:
            if counts["val"] < val_target:
                split = "val"
            elif counts["test"] < test_target:
                split = "test"
            elif counts["train"] < args.target_train_per_class:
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
            **{f"{k}_written": v for k, v in counts.items()},
        }

    by_key = {sample.key: sample for sample in samples}
    for key, split in tqdm(membership.items(), desc="Writing lesion-grouped dataset"):
        sample = by_key[key]
        destination = output_dir / split / sample.class_name
        destination.mkdir(parents=True, exist_ok=True)
        with Image.open(sample.path) as img:
            img = img.convert("RGB")
            if max(img.size) > args.resize_to:
                img.thumbnail((args.resize_to, args.resize_to), Image.LANCZOS)
            img.save(destination / f"{sample.path.stem}.jpg", "JPEG", quality=90)

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def split_stems(data_dir: Path, split: str) -> set[str]:
    return {p.stem for p in (data_dir / split).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}


def assert_lesion_disjoint(data_dir: Path, lookup: dict[str, str]) -> None:
    groups = {split: {group_of(s, lookup) for s in split_stems(data_dir, split)} for split in ("train", "val", "test")}
    overlaps = {
        "train&val": len(groups["train"] & groups["val"]),
        "train&test": len(groups["train"] & groups["test"]),
        "val&test": len(groups["val"] & groups["test"]),
    }
    print(f"Lesion-group overlap between splits: {overlaps}")
    if any(overlaps.values()):
        raise RuntimeError(f"Lesion groups cross split boundaries: {overlaps}. Delete {data_dir} and rebuild.")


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
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def build_train_val_loaders(data_dir: Path, imgsz: int, batch: int, workers: int):
    import torch
    from torchvision import datasets, transforms

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(imgsz, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_set = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_set = datasets.ImageFolder(data_dir / "val", transform=eval_transform(imgsz))
    if train_set.classes != sorted(APP_CLASSES) or val_set.classes != sorted(APP_CLASSES):
        raise RuntimeError(f"Unexpected class folders: {train_set.classes}")
    counts = [0] * len(train_set.classes)
    for _, idx in train_set.samples:
        counts[idx] += 1
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )
    return train_loader, val_loader, train_set.classes, counts


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None) -> tuple[float, float]:
    import torch

    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def train_backbone(backbone: str, data_dir: Path, checkpoint_path: Path, args: argparse.Namespace, device: str) -> None:
    import copy

    import timm
    import torch

    recipe = {**SHARED_RECIPE, **RECIPES[backbone], "epochs": args.epochs}
    print(f"\n=== Training {backbone} on the lesion-grouped split: {recipe} ===")
    train_loader, val_loader, class_names, counts = build_train_val_loaders(
        data_dir, recipe["imgsz"], recipe["batch"], args.workers
    )
    total = sum(counts)
    weights = [(total / (len(counts) * c)) ** recipe["class_weight_power"] for c in counts]
    print(f"Train per class: {dict(zip(class_names, counts))}")
    print(f"Class weights: {dict(zip(class_names, (round(w, 3) for w in weights)))}")

    model = timm.create_model(backbone, pretrained=True, num_classes=len(class_names), drop_rate=recipe["dropout"])
    model = model.to(device)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device), label_smoothing=recipe["label_smoothing"]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    epochs = recipe["epochs"]
    warmup = min(recipe["warmup_epochs"], max(epochs - 1, 0))
    if warmup > 0:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup),
            ],
            milestones=[warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler() if device.startswith("cuda") else None

    best_val_acc, best_epoch, best_state, stale = 0.0, 0, None, 0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
        scheduler.step()
        print(
            f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc, best_epoch, best_state, stale = val_acc, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= recipe["patience"]:
                print(f"Early stopping at epoch {epoch} (patience={recipe['patience']})")
                break

    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": class_names,
            "backbone": backbone,
            "imgsz": recipe["imgsz"],
            "split": "lesion_grouped",
            "recipe": recipe,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
        },
        checkpoint_path,
    )
    print(f"Saved {checkpoint_path} (best val_acc {best_val_acc:.4f} at epoch {best_epoch})")


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------


def load_checkpoint_model(path: Path):
    import timm
    import torch

    checkpoint = torch.load(path, map_location="cpu")
    model = timm.create_model(checkpoint["backbone"] if "backbone" in checkpoint else path.stem,
                              pretrained=False, num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, list(checkpoint["classes"]), checkpoint.get("imgsz", 224)


def collect_logits(path: Path, data_dir: Path, split: str, args: argparse.Namespace, device: str):
    import torch
    from torchvision import datasets

    model, classes, imgsz = load_checkpoint_model(path)
    if classes != sorted(APP_CLASSES):
        raise RuntimeError(f"{path.name}: unexpected class order {classes}")
    dataset = datasets.ImageFolder(data_dir / split, transform=eval_transform(imgsz))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=args.workers, pin_memory=True)
    model = model.to(device)
    logits, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            logits.append(model(images.to(device, non_blocking=True)).float().cpu())
            labels.append(targets)
    stems = [Path(p).stem for p, _ in dataset.samples]
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), stems


def softmax(logits, temperature: float = 1.0):
    import numpy as np

    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def blend(logits_pair, weight_b: float, temperature: float = 1.0):
    return (1 - weight_b) * softmax(logits_pair[0], temperature) + weight_b * softmax(logits_pair[1], temperature)


def fit_temperature(logits_pair, labels, weight_b: float) -> float:
    import numpy as np

    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.1, 5.0, 200):
        probs = blend(logits_pair, weight_b, t)
        nll = float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean())
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


# --------------------------------------------------------------------------
# Metrics (same definitions as evaluate_clinical_metrics_colab.py)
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
    import math

    if total == 0:
        return None
    z, p = 1.96, successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return [centre - half, centre + half]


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
    for low, high in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def argmax_metrics(probs, labels) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

    classes = sorted(APP_CLASSES)
    preds = probs.argmax(axis=1)
    matrix = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    mel, nev = classes.index("melanoma"), classes.index("melanocytic_nevus")
    present = sorted(set(labels.tolist()))
    return {
        "n": int(len(labels)),
        "n_per_class": {classes[i]: int((labels == i).sum()) for i in range(len(classes))},
        "accuracy": float((preds == labels).mean()),
        "accuracy_ci95": wilson_ci(int((preds == labels).sum()), len(labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, labels=present, average="macro", zero_division=0)),
        "recall_per_class": {
            classes[i]: float(matrix[i, i] / matrix[i].sum()) for i in range(len(classes)) if matrix[i].sum()
        },
        "melanoma_recall_ci95": wilson_ci(int(matrix[mel, mel]), int(matrix[mel].sum())),
        "mel_to_nev": f"{int(matrix[mel, nev])}/{int(matrix[mel].sum())}",
        "nev_to_mel": f"{int(matrix[nev, mel])}/{int(matrix[nev].sum())}",
        "confusion_matrix": matrix.tolist(),
    }


def uncertainty_flag_metrics(probs, labels, args: argparse.Namespace) -> dict:
    import numpy as np

    classes = sorted(APP_CLASSES)
    sorted_probs = np.sort(probs, axis=1)
    flagged = (sorted_probs[:, -1] < args.uncertainty_threshold) | (
        sorted_probs[:, -1] - sorted_probs[:, -2] < args.margin_threshold
    )
    correct = probs.argmax(axis=1) == labels
    malignant = [classes.index(c) for c in BINARY_TASKS["malignant"]]
    missed = np.isin(labels, malignant) & ~np.isin(probs.argmax(axis=1), malignant)
    return {
        "flag_rate": float(flagged.mean()),
        "accuracy_unflagged": float(correct[~flagged].mean()) if (~flagged).any() else None,
        "accuracy_flagged": float(correct[flagged].mean()) if flagged.any() else None,
        "missed_cancers_total": int(missed.sum()),
        "missed_cancers_flagged": int((missed & flagged).sum()),
    }


def task_arrays(probs, labels, task: str):
    import numpy as np

    classes = sorted(APP_CLASSES)
    idx = [classes.index(c) for c in BINARY_TASKS[task]]
    return np.isin(labels, idx).astype(int), probs[:, idx].sum(axis=1), np.isin(probs.argmax(axis=1), idx)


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
                f"{t:g}": {"threshold": thr, **operating_point(y, s >= thr, prevalences)} for t, thr in thresholds.items()
            },
        }
    )
    return result


def evaluate(probs, labels, thresholds, args, rng) -> dict:
    return {
        "argmax": argmax_metrics(probs, labels),
        "binary": {task: binary_metrics(probs, labels, task, thresholds[task], args, rng) for task in BINARY_TASKS},
        "ece_top1": expected_calibration_error(probs, labels),
        "uncertainty_flag": uncertainty_flag_metrics(probs, labels, args),
    }


def paired_comparison(new_probs, old_probs, labels, args, rng) -> dict:
    """New minus production on identical images, with paired bootstrap CIs."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    classes = sorted(APP_CLASSES)
    mel = classes.index("melanoma")
    y_mal, s_new, _ = task_arrays(new_probs, labels, "malignant")
    _, s_old, _ = task_arrays(old_probs, labels, "malignant")
    is_mel = labels == mel
    new_hit = new_probs.argmax(axis=1) == labels
    old_hit = old_probs.argmax(axis=1) == labels

    diffs = {"malignant_auroc": [], "melanoma_recall": [], "accuracy": []}
    for _ in range(args.bootstrap):
        idx = rng.integers(0, len(labels), len(labels))
        if y_mal[idx].min() != y_mal[idx].max():
            diffs["malignant_auroc"].append(roc_auc_score(y_mal[idx], s_new[idx]) - roc_auc_score(y_mal[idx], s_old[idx]))
        if is_mel[idx].any():
            diffs["melanoma_recall"].append(new_hit[idx][is_mel[idx]].mean() - old_hit[idx][is_mel[idx]].mean())
        diffs["accuracy"].append(new_hit[idx].mean() - old_hit[idx].mean())

    def summary(values: list[float], point: float) -> dict:
        if not values:
            return {"difference": point, "ci95": None}
        low, high = np.percentile(values, [2.5, 97.5])
        return {"difference": float(point), "ci95": [float(low), float(high)]}

    point_auroc = (
        roc_auc_score(y_mal, s_new) - roc_auc_score(y_mal, s_old) if y_mal.min() != y_mal.max() else float("nan")
    )
    point_mel = float(new_hit[is_mel].mean() - old_hit[is_mel].mean()) if is_mel.any() else float("nan")
    return {
        "malignant_auroc": summary(diffs["malignant_auroc"], point_auroc),
        "melanoma_recall": summary(diffs["melanoma_recall"], point_mel),
        "accuracy": summary(diffs["accuracy"], float(new_hit.mean() - old_hit.mean())),
        # Discordant pairs for a McNemar-style read on melanoma cases.
        "melanoma_only_new_correct": int((new_hit & ~old_hit & is_mel).sum()),
        "melanoma_only_production_correct": int((~new_hit & old_hit & is_mel).sum()),
    }


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"


def print_result(name: str, result: dict) -> None:
    a = result["argmax"]
    print(f"\n=== {name} (n={a['n']}) ===")
    print(
        f"accuracy {a['accuracy']:.3f} {fmt_ci(a['accuracy_ci95'])} | balanced acc {a['balanced_accuracy']:.3f} | "
        f"macro F1 {a['macro_f1']:.3f} | mel recall {a['recall_per_class'].get('melanoma', float('nan')):.3f} "
        f"{fmt_ci(a['melanoma_recall_ci95'])} | mel->nev {a['mel_to_nev']} | nev->mel {a['nev_to_mel']}"
    )
    for task, m in result["binary"].items():
        head = f"  [{task}] pos={m['n_positive']} neg={m['n_negative']}"
        if "auroc" not in m:
            print(f"{head} {m.get('note', '')}")
            continue
        rule = m["current_rule_argmax"]
        print(
            f"{head} AUROC {m['auroc']:.3f} {fmt_ci(m['auroc_ci95'])} | pAUC {m['pauc']:.3f}/{m['pauc_max']:.1f} "
            f"{fmt_ci(m['pauc_ci95'])} | argmax rule: sens {rule['sensitivity']:.3f} spec {rule['specificity']:.3f}"
        )
        for target, op in m["operating_points_val_thresholds"].items():
            print(
                f"      target sens {target} (thr {op['threshold']:.3f}): sens {op['sensitivity']:.3f} "
                f"spec {op['specificity']:.3f} | {op['false_alarms_per_100_benign']} false alarms/100 benign"
            )
    u = result["uncertainty_flag"]
    print(
        f"  ECE {result['ece_top1']:.3f} | flag fires on {u['flag_rate']:.1%}, acc unflagged "
        f"{u['accuracy_unflagged']} vs flagged {u['accuracy_flagged']} | missed cancers flagged "
        f"{u['missed_cancers_flagged']}/{u['missed_cancers_total']}"
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "lesion_grouped_cls"
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else workdir / "raw"
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    import numpy as np
    import torch

    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    ensure_raw_datasets(raw_dir, args.skip_download)
    ham = collect_ham10000(raw_dir / "ham10000")
    isic = collect_isic2019(raw_dir / "isic2019")
    pad = collect_pad_ufes20(raw_dir / "pad_ufes20")
    samples = dedupe_samples(ham + isic + pad)
    lookup = build_group_lookup(ham, isic, pad)
    print(f"HAM10000: {len(ham)}, ISIC 2019: {len(isic)}, PAD-UFES-20: {len(pad)}, deduped: {len(samples)}")

    if all((data_dir / split).is_dir() for split in ("train", "val", "test")):
        print(f"Lesion-grouped dataset present at {data_dir}, reusing it.")
    else:
        build_lesion_grouped_dataset(samples, lookup, data_dir, args)
    assert_lesion_disjoint(data_dir, lookup)

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    if backbones != ["efficientnet_b3", "convnext_tiny"]:
        print(f"NOTE: non-default backbones {backbones}; ensemble expects exactly two, in order (A, B).")
    checkpoints = {b: export_dir / f"best_{b}_lesiongrouped.pt" for b in backbones}
    for backbone, path in checkpoints.items():
        if path.exists() and not args.retrain:
            print(f"Checkpoint exists, skipping training: {path}")
            continue
        set_seed(args.seed)
        train_backbone(backbone, data_dir, path, args, device)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ---- Evaluate the new ensemble on the clean split ----
    logits: dict[str, dict] = {}
    for split in ("val", "test"):
        pair, labels_ref, stems_ref = [], None, None
        for backbone in backbones:
            split_logits, labels, stems = collect_logits(checkpoints[backbone], data_dir, split, args, device)
            if labels_ref is not None and not np.array_equal(labels, labels_ref):
                raise RuntimeError("Label order differs between models.")
            pair.append(split_logits)
            labels_ref, stems_ref = labels, stems
        logits[split] = {"pair": pair, "labels": labels_ref, "stems": stems_ref}

    w = args.ensemble_weight
    temperature = fit_temperature(logits["val"]["pair"], logits["val"]["labels"], w)
    print(f"\nTemperature fitted on clean val: T = {temperature:.3f} (T < 1 sharpens, T > 1 softens)")

    targets = [float(t) for t in args.target_sensitivities.split(",") if t.strip()]
    val_probs = blend(logits["val"]["pair"], w)
    thresholds = {
        task: {t: threshold_for_sensitivity(*task_arrays(val_probs, logits["val"]["labels"], task)[:2], t) for t in targets}
        for task in BINARY_TASKS
    }

    test_labels = logits["test"]["labels"]
    test_stems = np.array(logits["test"]["stems"]).astype(str)
    test_probs = blend(logits["test"]["pair"], w)
    test_probs_calibrated = blend(logits["test"]["pair"], w, temperature)
    smartphone = np.char.startswith(test_stems, SMARTPHONE_PREFIX)

    results: dict = {}
    for name, mask in {
        "new_ensemble/test/all": np.ones(len(test_labels), dtype=bool),
        "new_ensemble/test/dermoscopy": ~smartphone,
        "new_ensemble/test/smartphone": smartphone,
    }.items():
        if mask.any():
            results[name] = evaluate(test_probs[mask], test_labels[mask], thresholds, args, rng)
            print_result(name, results[name])

    calibration = {
        "temperature": temperature,
        "ece_val_before": expected_calibration_error(val_probs, logits["val"]["labels"]),
        "ece_val_after": expected_calibration_error(blend(logits["val"]["pair"], w, temperature), logits["val"]["labels"]),
        "ece_test_before": expected_calibration_error(test_probs, test_labels),
        "ece_test_after": expected_calibration_error(test_probs_calibrated, test_labels),
        "uncertainty_flag_test_before": uncertainty_flag_metrics(test_probs, test_labels, args),
        "uncertainty_flag_test_after": uncertainty_flag_metrics(test_probs_calibrated, test_labels, args),
    }
    print(f"\nCalibration: {json.dumps(calibration, indent=2)}")

    # ---- Head-to-head with production on lesions neither model has seen ----
    comparison: dict = {}
    production_dir = Path(args.production_dir).resolve() if args.production_dir else None
    production_paths = (
        [production_dir / "best_efficientnet_b3.pt", production_dir / "best_convnext_tiny.pt"] if production_dir else []
    )
    if production_paths and all(p.exists() for p in production_paths):
        production_seen_groups = {group_of(s, lookup) for s in replay_production_seen_stems(samples)}
        fair = np.array([group_of(s, lookup) not in production_seen_groups for s in test_stems])
        print(f"\nFair subset (lesions unseen by both ensembles): {int(fair.sum())}/{len(fair)} test images")
        old_probs = blend([collect_logits(p, data_dir, "test", args, device)[0] for p in production_paths], w)
        # Production thresholds come from the part of the new val split production never saw.
        old_val_probs = blend([collect_logits(p, data_dir, "val", args, device)[0] for p in production_paths], w)
        val_labels = logits["val"]["labels"]
        fair_val = np.array([group_of(s, lookup) not in production_seen_groups for s in logits["val"]["stems"]])
        production_thresholds = {
            task: {
                t: threshold_for_sensitivity(*task_arrays(old_val_probs[fair_val], val_labels[fair_val], task)[:2], t)
                for t in targets
            }
            for task in BINARY_TASKS
        }
        comparison = {
            "n_fair": int(fair.sum()),
            "n_fair_val_for_production_thresholds": int(fair_val.sum()),
            "new": evaluate(test_probs[fair], test_labels[fair], thresholds, args, rng),
            "production": evaluate(old_probs[fair], test_labels[fair], production_thresholds, args, rng),
            "difference_new_minus_production": paired_comparison(test_probs[fair], old_probs[fair], test_labels[fair], args, rng),
            "note": "Production B3 fairness assumes its 2026-08-13 train set was a subset of the replayed 3000-cap selection.",
        }
        print_result("fair subset / NEW ensemble", comparison["new"])
        print_result("fair subset / PRODUCTION ensemble", comparison["production"])
        print(f"\nNew minus production (paired bootstrap): {json.dumps(comparison['difference_new_minus_production'], indent=2)}")
    elif production_dir:
        print(f"\nWARNING: production checkpoints not found in {production_dir}; skipping the head-to-head.")

    summary = {
        "data_dir": str(data_dir),
        "checkpoints": {b: str(p) for b, p in checkpoints.items()},
        "recipes": {b: {**SHARED_RECIPE, **RECIPES[b], "epochs": args.epochs} for b in backbones},
        "ensemble_weight_convnext": w,
        "split_caps": {"val": args.max_val_per_class, "test": args.max_test_per_class, "train": args.target_train_per_class},
        "val_thresholds": {task: {f"{t:g}": v for t, v in th.items()} for task, th in thresholds.items()},
        "calibration": calibration,
        "results": results,
        "comparison_with_production": comparison,
    }
    summary_path = export_dir / "lesion_grouped_ensemble_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {summary_path}")
    print(
        "Backend config to try these weights (after reviewing the results):\n"
        "  DERMAVISION_CLASSIFICATION_BACKEND=ensemble\n"
        f"  DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS={','.join(p.name for p in checkpoints.values())}\n"
        f"  DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS={1 - w:g},{w:g}"
    )


if __name__ == "__main__":
    main()
