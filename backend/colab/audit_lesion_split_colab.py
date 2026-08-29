"""Audit DermaVision's Stage B train/val/test split for lesion-level data
leakage, then re-evaluate the already-trained production checkpoints
(EfficientNet-B3 + ConvNeXt-Tiny) on a corrected, lesion-disjoint test split.

Why this exists: a 2026 audit ("Evaluation Integrity in Hybrid
Quantum-Classical Skin Lesion Classification: A Data-Leakage Audit and
Lesion-Level Correction on HAM10000") found that HAM10000 contains multiple
photos of the same physical lesion (`lesion_id`) under different filenames,
and that a naive per-image random split lets photos of the same lesion land
in both train and test -- inflating reported accuracy. This project's own
dataset-building code (train_balanced_ham_isic_colab.py,
train_efficientnet_cls_colab.py) splits per-image, with no lesion_id
awareness at all, so it's exposed to exactly this failure mode.

Fully self-contained, paste-into-one-Colab-cell, same convention as the other
train_*_colab.py / calibrate_*_colab.py scripts. Does NOT import from them at
runtime (dataset-building code is duplicated on purpose). Does NOT retrain
anything -- read-only w.r.t. the checkpoints, same spirit as
calibrate_ensemble_efficientnet_colab.py.

What it does:
1) Downloads HAM10000 + ISIC 2019 (GroundTruth *and* Training_Metadata, for
   lesion_id) + PAD-UFES-20, same sources as the training scripts.
2) Groups every image by lesion_id (HAM10000's `lesion_id` column;
   PAD-UFES-20's `lesion_id` column; ISIC 2019's Training_Metadata `lesion_id`
   column if the Kaggle mirror includes it -- falls back to a single-image
   group per sample, with a printed warning, if not found for a source).
   Reports overlap stats (how many lesion groups have >1 image, how many
   images that affects) *before* touching the split.
3) Builds a NEW dataset directory (`<workdir>/lesion_safe_cls`, separate from
   `balanced_yolo_cls` -- never overwrites the dataset the production
   checkpoints were trained on) where every lesion group lands entirely in
   one split -- no lesion's photos ever cross train/val/test boundaries.
   Same class taxonomy, same target-train-per-class/max-val/max-test caps as
   the original scripts, so results are as close to apples-to-apples as
   possible.
4) Loads the ALREADY-TRAINED production checkpoints (best_efficientnet_b3.pt,
   best_convnext_tiny.pt -- you must upload these to Colab first, e.g. via
   Drive mount; they are not re-downloadable from Kaggle) and evaluates each
   solo, plus the 0.5/0.5 ensemble matching backend/main.py's
   EnsembleClassifierBackend exactly (per-model softmax, weighted sum), on
   this new lesion-disjoint test split.
5) Prints the same four axes this project tracks (accuracy, melanoma recall,
   mel->nev, nev->mel) next to the documented production baseline
   (84.2% / 0.88 / 14 / 27, from the original per-image-split test set) so
   the delta is immediately visible.

This does NOT retrain the checkpoints and does NOT touch backend/main.py or
the production dataset. If accuracy holds up on the lesion-disjoint split,
the current numbers are trustworthy as-is. If it drops meaningfully, that's
the signal to retrain on a lesion-safe split before trusting Stage B's
reported numbers further.

Usage (Colab), assuming best_efficientnet_b3.pt / best_convnext_tiny.pt are
already uploaded (e.g. Drive-mounted at the paths below):

    !python audit_lesion_split_colab.py \\
        --b3-path /content/drive/MyDrive/best_efficientnet_b3.pt \\
        --convnext-path /content/drive/MyDrive/best_convnext_tiny.pt
"""

from __future__ import annotations

import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "timm", "scikit-learn", "pillow",
     "torch", "torchvision", "kaggle", "pandas", "tqdm"],
    check=True,
)

import argparse
import json
import random
import shutil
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

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Documented production baseline (TODO.md), from the ORIGINAL per-image split
# -- printed alongside the lesion-safe result for comparison. Not the same
# test images, but same source pool/ratios, so it's the best available
# reference point.
BASELINE_ACCURACY = 0.842
BASELINE_MELANOMA_RECALL = 0.88
BASELINE_MEL_TO_NEV = 14
BASELINE_NEV_TO_MEL = 27


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    source: str
    key: str
    lesion_id: str  # "" if unknown -- falls back to a singleton group (== key)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Stage B's train/test split for lesion-level leakage and "
        "re-evaluate the production checkpoints on a lesion-disjoint split."
    )
    parser.add_argument("--workdir", default="/content/dermavision_lesion_audit")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Where to build the lesion-safe dataset. Default: <workdir>/lesion_safe_cls",
    )
    parser.add_argument(
        "--b3-path",
        default=None,
        help="Path to the already-trained best_efficientnet_b3.pt (upload it first, "
        "e.g. via Drive mount). Default: <workdir>/checkpoints/best_efficientnet_b3.pt",
    )
    parser.add_argument(
        "--convnext-path",
        default=None,
        help="Path to the already-trained best_convnext_tiny.pt. "
        "Default: <workdir>/checkpoints/best_convnext_tiny.pt",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Where to write result JSON. Default: <workdir>/export",
    )
    parser.add_argument(
        "--ensemble-weight",
        type=float,
        default=0.5,
        help="ConvNeXt weight in the blend (EfficientNet-B3 weight = 1 - this), "
        "matching the production DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS default.",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    # Must match the values used for the original B3/ConvNeXt training runs
    # for the comparison to mean anything -- except --max-test-per-class,
    # raised above the original 200 on purpose (see below).
    parser.add_argument("--target-train-per-class", type=int, default=3000)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    # Raised from 200 -> 500: the first audit run's nev->mel improvement
    # (27/200 -> 16/200) was only borderline-significant (two-proportion
    # z-test, p~0.075) at n=200. A bigger test pool narrows that confidence
    # interval. classes with fewer than 500 lesions available (e.g.
    # dermatofibroma, vascular_lesion) are unaffected -- the existing
    # min(max_test, round(n*0.10)) cap logic already plateaus at whatever's
    # available, so this only grows test sets for classes that have the data
    # to support it (melanocytic_nevus, melanoma, basal_cell_carcinoma,
    # benign_keratosis_like all have enough lesion groups to reach 500).
    parser.add_argument("--max-test-per-class", type=int, default=500)
    parser.add_argument("--resize-to", type=int, default=320)
    parser.add_argument("--skip-download", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime arguments: {' '.join(unknown)}")
    return args


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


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


def collect_ham10000(root: Path) -> list[Sample]:
    import pandas as pd

    metadata = find_first(root, ("HAM10000_metadata.csv", "ham10000_metadata.csv"))
    if metadata is None:
        raise FileNotFoundError(f"Cannot find HAM10000_metadata.csv under {root}")
    images = image_index(root)
    df = pd.read_csv(metadata)

    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        dx = str(getattr(row, "dx", "")).strip().lower()
        image_id = str(getattr(row, "image_id", "")).strip()
        lesion_id = str(getattr(row, "lesion_id", "")).strip()
        class_name = HAM_DX_MAP.get(dx)
        path = images.get(image_id)
        if class_name and path:
            samples.append(
                Sample(
                    path=path,
                    class_name=class_name,
                    source="ham10000",
                    key=f"ham10000:{image_id}",
                    lesion_id=lesion_id,
                )
            )
    return samples


def collect_isic2019(root: Path) -> list[Sample]:
    import pandas as pd

    gt_candidates = sorted(root.rglob("*GroundTruth*.csv")) + sorted(root.rglob("*groundtruth*.csv"))
    if not gt_candidates:
        return []
    images = image_index(root)
    gt_df = pd.read_csv(gt_candidates[0])

    image_column = None
    for candidate in ("image", "image_id", "Image", "ID"):
        if candidate in gt_df.columns:
            image_column = candidate
            break
    if image_column is None:
        return []

    # Separate file from the GroundTruth CSV -- released alongside it by the
    # ISIC challenge, and carries lesion_id/age/sex/site. Some Kaggle mirrors
    # of "andrewmvd/isic-2019" include it, some don't -- degrade gracefully.
    meta_candidates = sorted(root.rglob("*Metadata*.csv")) + sorted(root.rglob("*metadata*.csv"))
    lesion_by_image: dict[str, str] = {}
    if meta_candidates:
        meta_df = pd.read_csv(meta_candidates[0])
        meta_image_col = None
        for candidate in ("image", "image_id", "Image", "ID"):
            if candidate in meta_df.columns:
                meta_image_col = candidate
                break
        if meta_image_col is not None and "lesion_id" in meta_df.columns:
            for row in meta_df.itertuples(index=False):
                img = str(getattr(row, meta_image_col)).strip()
                lid = getattr(row, "lesion_id")
                lesion_by_image[img] = "" if pd.isna(lid) else str(lid).strip()
    if not lesion_by_image:
        print(
            "WARNING: no usable ISIC 2019 Training_Metadata.csv with lesion_id found -- "
            "ISIC 2019 samples will each be treated as their own lesion group (same as "
            "the original per-image split). Only HAM10000/PAD-UFES-20 leakage is corrected "
            "by this audit; ISIC 2019 leakage (if any) is NOT ruled out."
        )

    available_columns = [column for column in ISIC_COLUMN_MAP if column in gt_df.columns]
    samples: list[Sample] = []
    for row in gt_df.itertuples(index=False):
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
            samples.append(
                Sample(
                    path=path,
                    class_name=class_name,
                    source="isic2019",
                    key=f"isic2019:{image_id}",
                    lesion_id=lesion_by_image.get(image_id, ""),
                )
            )
    return samples


def collect_pad_ufes20(root: Path) -> list[Sample]:
    import pandas as pd

    metadata = find_first(root, ("metadata.csv",))
    if metadata is None:
        raise FileNotFoundError(f"Cannot find metadata.csv under {root}")
    images = image_index(root)
    df = pd.read_csv(metadata)

    samples: list[Sample] = []
    for row in df.itertuples(index=False):
        diagnostic = str(getattr(row, "diagnostic", "")).strip().upper()
        image_id = str(getattr(row, "img_id", "")).strip()
        lesion_id_raw = getattr(row, "lesion_id", "")
        lesion_id = "" if pd.isna(lesion_id_raw) else str(lesion_id_raw).strip()
        class_name = PAD_UFES_DIAGNOSTIC_MAP.get(diagnostic)
        path = images.get(Path(image_id).stem)
        if class_name and path:
            samples.append(
                Sample(
                    path=path,
                    class_name=class_name,
                    source="pad_ufes20",
                    key=f"pad_ufes20:{image_id}",
                    lesion_id=lesion_id,
                )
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


def group_key(sample: Sample) -> str:
    if sample.lesion_id:
        return f"{sample.source}:{sample.lesion_id}"
    return sample.key


def split_class_samples_lesion_safe(
    class_samples: list[Sample], max_val: int, max_test: int, rng: random.Random
) -> tuple[list[Sample], list[Sample], list[Sample], dict]:
    groups: dict[str, list[Sample]] = {}
    for sample in class_samples:
        groups.setdefault(group_key(sample), []).append(sample)

    group_list = list(groups.values())
    rng.shuffle(group_list)

    n = len(class_samples)
    val_target = min(max_val, max(1, round(n * 0.10)))
    test_target = min(max_test, max(1, round(n * 0.10)))

    val: list[Sample] = []
    test: list[Sample] = []
    train: list[Sample] = []
    for group in group_list:
        if len(val) < val_target:
            val.extend(group)
        elif len(test) < test_target:
            test.extend(group)
        else:
            train.extend(group)

    multi = [g for g in groups.values() if len(g) > 1]
    stats = {
        "n_groups": len(groups),
        "n_multi_image_groups": len(multi),
        "n_samples_in_multi_image_groups": sum(len(g) for g in multi),
        "max_group_size": max((len(g) for g in groups.values()), default=0),
    }
    return train, val, test, stats


def copy_sample(sample: Sample, destination_dir: Path, resize_to: int) -> None:
    from PIL import Image

    destination_dir.mkdir(parents=True, exist_ok=True)
    dst_name = f"{sample.path.stem}.jpg"
    with Image.open(sample.path) as img:
        img = img.convert("RGB")
        if max(img.size) > resize_to:
            img.thumbnail((resize_to, resize_to), Image.LANCZOS)
        img.save(destination_dir / dst_name, "JPEG", quality=90)


def build_lesion_safe_dataset(
    samples: list[Sample],
    output_dir: Path,
    target_train_per_class: int,
    max_val_per_class: int,
    max_test_per_class: int,
    seed: int,
    resize_to: int,
) -> None:
    from tqdm import tqdm

    if output_dir.exists():
        shutil.rmtree(output_dir)

    rng = random.Random(seed)
    by_class = {class_name: [] for class_name in APP_CLASSES}
    for sample in samples:
        by_class[sample.class_name].append(sample)

    manifest: dict[str, dict] = {}
    print("\n=== Lesion-group overlap (leakage risk) before splitting ===")
    print(f"{'class':<24}{'n_images':>10}{'n_groups':>10}{'multi_grp':>11}{'imgs_in_multi':>15}")

    for class_name in APP_CLASSES:
        class_samples = by_class[class_name]
        if not class_samples:
            raise RuntimeError(f"No samples for class: {class_name}")

        train, val, test, stats = split_class_samples_lesion_safe(
            class_samples, max_val=max_val_per_class, max_test=max_test_per_class, rng=rng
        )
        print(
            f"{class_name:<24}{len(class_samples):>10}{stats['n_groups']:>10}"
            f"{stats['n_multi_image_groups']:>11}{stats['n_samples_in_multi_image_groups']:>15}"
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
            **stats,
        }

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print("\nLesion-safe dataset manifest saved.")


def ensure_lesion_safe_dataset(data_dir: Path, workdir: Path, args: argparse.Namespace) -> None:
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir() and (data_dir / "test").is_dir():
        print(f"Lesion-safe dataset already present at {data_dir}, skipping build.")
        return

    print(f"No dataset at {data_dir}, downloading sources and building the lesion-safe split...")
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

    build_lesion_safe_dataset(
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
    """Mirrors backend/main.py's EfficientNetClassifierBackend preprocessing exactly:
    Resize(imgsz*1.14) -> CenterCrop(imgsz) -> ToTensor -> ImageNet normalize."""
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


def load_checkpoint_model(path: Path):
    import timm
    import torch

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Upload the already-trained weights first "
            "(e.g. Drive mount), or pass the right --b3-path/--convnext-path."
        )
    checkpoint = torch.load(path, map_location="cpu")
    classes: list[str] = checkpoint["classes"]
    backbone = checkpoint.get("backbone", "efficientnet_b3")
    imgsz = checkpoint.get("imgsz", 224)

    model = timm.create_model(backbone, pretrained=False, num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes, backbone, imgsz


def collect_probs(model, loader, device: str):
    import torch

    model = model.to(device)
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu())
            all_labels.append(labels)
    return torch.cat(all_probs), torch.cat(all_labels)


def evaluate_probs(probs, labels, class_names: list[str], report_path: Path, label: str) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix

    preds = probs.argmax(dim=1)
    y_true = [class_names[i] for i in labels.tolist()]
    y_pred = [class_names[i] for i in preds.tolist()]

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

    mel_idx = class_names.index("melanoma")
    nev_idx = class_names.index("melanocytic_nevus")
    matrix_list = matrix.tolist()
    mel_to_nev = matrix_list[mel_idx][nev_idx]
    nev_to_mel = matrix_list[nev_idx][mel_idx]

    print(f"\n=== {label} ===")
    print(f"n = {len(y_true)}, accuracy = {report_dict['accuracy']:.4f}")
    print(f"melanoma recall = {report_dict['melanoma']['recall']:.4f}")
    print(f"melanoma -> melanocytic_nevus (missed cancer): {mel_to_nev}/{sum(matrix_list[mel_idx])}")
    print(f"melanocytic_nevus -> melanoma (false alarm): {nev_to_mel}/{sum(matrix_list[nev_idx])}")
    print(report_text)

    return {
        "accuracy": report_dict["accuracy"],
        "melanoma_recall": report_dict["melanoma"]["recall"],
        "mel_to_nev": mel_to_nev,
        "nev_to_mel": nev_to_mel,
    }


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    # Default dir name includes the test-cap so a different --max-test-per-class
    # never silently reuses a dataset built with a different (stale) cap --
    # ensure_lesion_safe_dataset() only rebuilds when the dir doesn't exist yet.
    data_dir = (
        Path(args.data_dir).resolve()
        if args.data_dir
        else workdir / f"lesion_safe_cls_test{args.max_test_per_class}"
    )
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export"
    b3_path = Path(args.b3_path).resolve() if args.b3_path else workdir / "checkpoints" / "best_efficientnet_b3.pt"
    convnext_path = (
        Path(args.convnext_path).resolve()
        if args.convnext_path
        else workdir / "checkpoints" / "best_convnext_tiny.pt"
    )

    set_seed(args.seed)
    ensure_lesion_safe_dataset(data_dir=data_dir, workdir=workdir, args=args)

    import torch

    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"CUDA not available, falling back to device={device}")

    b3_model, b3_classes, _, b3_imgsz = load_checkpoint_model(b3_path)
    convnext_model, convnext_classes, _, convnext_imgsz = load_checkpoint_model(convnext_path)
    if b3_classes != convnext_classes:
        raise RuntimeError(f"Class order mismatch: B3={b3_classes} ConvNeXt={convnext_classes}")
    class_names = list(b3_classes)
    print(f"\nClasses ({len(class_names)}): {class_names}")
    print(f"B3 imgsz={b3_imgsz}, ConvNeXt-Tiny imgsz={convnext_imgsz}")

    b3_loader, _ = build_eval_loader(data_dir, "test", b3_imgsz, args.batch, args.workers)
    convnext_loader, _ = build_eval_loader(data_dir, "test", convnext_imgsz, args.batch, args.workers)

    b3_probs, b3_labels = collect_probs(b3_model, b3_loader, device)
    convnext_probs, convnext_labels = collect_probs(convnext_model, convnext_loader, device)

    if not torch.equal(b3_labels, convnext_labels):
        raise RuntimeError(
            "B3 and ConvNeXt test-loader labels don't line up positionally -- "
            "ImageFolder ordering mismatch, re-check the dataset build."
        )

    export_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    results["b3_only"] = evaluate_probs(
        b3_probs, b3_labels, class_names, export_dir / "lesion_safe_b3_only.json", "B3 only (lesion-safe split)"
    )
    results["convnext_only"] = evaluate_probs(
        convnext_probs, convnext_labels, class_names, export_dir / "lesion_safe_convnext_only.json",
        "ConvNeXt-Tiny only (lesion-safe split)",
    )

    w = args.ensemble_weight
    blended = (1 - w) * b3_probs + w * convnext_probs
    results["ensemble"] = evaluate_probs(
        blended, b3_labels, class_names, export_dir / "lesion_safe_ensemble.json",
        f"Ensemble B3={1 - w:g}/ConvNeXt={w:g} (lesion-safe split, production weights)",
    )

    print("\n=== Lesion-safe result vs. documented production baseline ===")
    print("(different test images -- same source pool/ratios -- best available comparison)")
    print(f"{'':<12}{'accuracy':>10}{'mel_recall':>12}{'mel->nev':>10}{'nev->mel':>10}")
    print(
        f"{'baseline':<12}{BASELINE_ACCURACY:>10.4f}{BASELINE_MELANOMA_RECALL:>12.4f}"
        f"{BASELINE_MEL_TO_NEV:>10}{BASELINE_NEV_TO_MEL:>10}"
    )
    e = results["ensemble"]
    print(f"{'lesion_safe':<12}{e['accuracy']:>10.4f}{e['melanoma_recall']:>12.4f}{e['mel_to_nev']:>10}{e['nev_to_mel']:>10}")

    summary_path = export_dir / "lesion_leakage_audit_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "results": results,
                "baseline": {
                    "accuracy": BASELINE_ACCURACY,
                    "melanoma_recall": BASELINE_MELANOMA_RECALL,
                    "mel_to_nev": BASELINE_MEL_TO_NEV,
                    "nev_to_mel": BASELINE_NEV_TO_MEL,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nFull summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
