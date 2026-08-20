"""Post-hoc experiments on already-trained EfficientNet Stage B checkpoints:
no retraining, just measurement. Companion to train_efficientnet_cls_colab.py,
run AFTER you already have best_efficientnet_b3.pt and best_efficientnet_b5.pt
(from that script's --workdir/export, ideally persisted on Drive).

Fully self-contained: paste this whole file into a single Colab cell and run it,
same convention as the other train_*_colab.py scripts. It does NOT import from
train_efficientnet_cls_colab.py at runtime, so the dataset-building code below
is duplicated on purpose (paste-into-one-cell usage, not multi-file upload).
Rebuilding is skipped automatically if the dataset already exists at
--data-dir (e.g. persisted on Drive from the earlier B3/B5 training runs) --
this is the expected common case, since you already trained both checkpoints
on that exact split.

Two independent experiments, both read-only w.r.t. the checkpoints:

1) Temperature scaling for EfficientNet-B5 (TODO.md, "do zrobienia" item 1).
   Fits a single scalar T on the B5 checkpoint's validation-split logits by
   minimizing NLL (LBFGS) -- standard post-hoc calibration, does NOT change
   which class wins (argmax/accuracy/recall are identical before and after).
   What changes is the *reported confidence*. We then measure, on the held-out
   test split, specifically the melanocytic_nevus -> melanoma false positives
   (34/200 in the uncalibrated B5 run, see TODO.md) and report how many of
   those drop below DERMAVISION_CLASSIFICATION_THRESHOLD (0.65) after
   calibration -- i.e. how many would now correctly get flagged `uncertain`
   instead of shown as a confident "melanoma" result.

2) Ensemble of B3 + B5 (TODO.md, "do zrobienia" item 2). Averages softmax
   probabilities at a sweep of blend weights (--ensemble-weights), evaluates
   each blend on the test split with the same metrics format as the training
   scripts (test_metrics_ensemble_w<weight>.json), and prints a summary table
   focused on the two clinically-relevant confusion directions:
   melanoma -> melanocytic_nevus (missed cancer) and
   melanocytic_nevus -> melanoma (false alarm), against the B3-only and
   B5-only baselines recomputed on the same split for a fair comparison.

Usage (Colab), assuming Drive already has the dataset + both checkpoints from
earlier train_efficientnet_cls_colab.py runs:

    !python calibrate_ensemble_efficientnet_colab.py \\
        --workdir /content/drive/MyDrive/dermavision_cls_repair

This does NOT wire anything into backend/main.py -- it's a measurement step.
If the results look good, applying them in production (loading T for the
efficientnet backend, or adding an ensemble backend) is a follow-up.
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

# Must match backend/main.py defaults so "would this now be flagged
# uncertain" is measured against the real production threshold.
CLASSIFICATION_THRESHOLD = 0.65


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    source: str
    key: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Temperature-scale the EfficientNet-B5 checkpoint and evaluate a "
        "B3+B5 ensemble, on the same held-out split used to train both."
    )
    parser.add_argument("--workdir", default="/content/dermavision_cls_repair")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Dataset dir (train/val/test subfolders). Default: <workdir>/balanced_yolo_cls",
    )
    parser.add_argument(
        "--b3-path",
        default=None,
        help="Path to best_efficientnet_b3.pt. Default: <workdir>/export/best_efficientnet_b3.pt",
    )
    parser.add_argument(
        "--b5-path",
        default=None,
        help="Path to best_efficientnet_b5.pt. Default: <workdir>/export/best_efficientnet_b5.pt",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Where to write metrics/calibration JSON. Default: <workdir>/export",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument(
        "--ensemble-weights",
        default="0.3,0.5,0.7",
        help="Comma-separated B5 blend weights to sweep (B3 weight = 1 - w).",
    )
    # Dataset-build params, only used if the dataset doesn't exist yet at --data-dir.
    # Must match the values used for the B3/B5 training runs, or the split (and
    # therefore the comparison) won't be identical.
    parser.add_argument("--target-train-per-class", type=int, default=3000)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    parser.add_argument("--max-test-per-class", type=int, default=200)
    parser.add_argument("--resize-to", type=int, default=320)
    parser.add_argument("--skip-download", action="store_true")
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
        path for path in (output_dir / "train").rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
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
    """val/ or test/ only, no augmentation, no train_loader (not needed here)."""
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
            f"Checkpoint not found: {path}. Train it first with train_efficientnet_cls_colab.py, "
            "or pass the right --b3-path/--b5-path."
        )
    checkpoint = torch.load(path, map_location="cpu")
    classes: list[str] = checkpoint["classes"]
    backbone = checkpoint.get("backbone", "efficientnet_b3")
    imgsz = checkpoint.get("imgsz", 224)

    model = timm.create_model(backbone, pretrained=False, num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes, backbone, imgsz


def collect_logits(model, loader, device: str):
    import torch

    model = model.to(device)
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def fit_temperature(logits, labels) -> tuple[float, float, float]:
    """Standard post-hoc calibration (Guo et al., 2017): fit a single scalar T
    minimizing NLL on held-out logits/labels via LBFGS. Returns (T, nll_before,
    nll_after). Does not touch argmax -- ranking/accuracy are unaffected."""
    import torch

    nll_criterion = torch.nn.CrossEntropyLoss()
    nll_before = float(nll_criterion(logits, labels).item())

    temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = nll_criterion(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted_t = float(temperature.detach().clamp(min=0.05).item())
    nll_after = float(nll_criterion(logits / fitted_t, labels).item())
    return fitted_t, nll_before, nll_after


def evaluate_probs(
    probs, labels, class_names: list[str], report_path: Path, label: str
) -> dict:
    import torch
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
    print(f"melanoma -> melanocytic_nevus (missed cancer): {mel_to_nev}/{sum(matrix_list[mel_idx])}")
    print(f"melanocytic_nevus -> melanoma (false alarm): {nev_to_mel}/{sum(matrix_list[nev_idx])}")
    print(f"Full report saved to: {report_path}")

    return {
        "accuracy": report_dict["accuracy"],
        "melanoma_recall": report_dict["melanoma"]["recall"],
        "mel_to_nev": mel_to_nev,
        "nev_to_mel": nev_to_mel,
    }


def run_temperature_scaling_experiment(
    b5_model, class_names: list[str], b5_imgsz: int, data_dir: Path, args: argparse.Namespace, device: str, export_dir: Path
) -> None:
    import torch

    print("\n--- Experiment 1: temperature scaling (EfficientNet-B5) ---")
    val_loader, _ = build_eval_loader(data_dir, "val", b5_imgsz, args.batch, args.workers)
    test_loader, _ = build_eval_loader(data_dir, "test", b5_imgsz, args.batch, args.workers)

    val_logits, val_labels = collect_logits(b5_model, val_loader, device)
    test_logits, test_labels = collect_logits(b5_model, test_loader, device)

    fitted_t, nll_before, nll_after = fit_temperature(val_logits, val_labels)
    print(f"Fitted temperature T = {fitted_t:.4f} (val NLL {nll_before:.4f} -> {nll_after:.4f})")

    probs_uncalibrated = torch.softmax(test_logits, dim=1)
    probs_calibrated = torch.softmax(test_logits / fitted_t, dim=1)

    preds = probs_uncalibrated.argmax(dim=1)  # identical for calibrated, T doesn't change argmax
    nev_idx = class_names.index("melanocytic_nevus")
    mel_idx = class_names.index("melanoma")

    # The exact false-positive subset documented in TODO.md: true nevus, predicted melanoma.
    fp_mask = (test_labels == nev_idx) & (preds == mel_idx)
    fp_count = int(fp_mask.sum().item())

    conf_before = probs_uncalibrated[fp_mask, mel_idx]
    conf_after = probs_calibrated[fp_mask, mel_idx]
    now_uncertain = int((conf_after < CLASSIFICATION_THRESHOLD).sum().item())
    were_uncertain = int((conf_before < CLASSIFICATION_THRESHOLD).sum().item())

    print(f"\nmelanocytic_nevus -> melanoma false positives in test set: {fp_count}")
    if fp_count:
        print(f"  avg confidence before calibration: {conf_before.mean().item():.3f}")
        print(f"  avg confidence after calibration:  {conf_after.mean().item():.3f}")
        print(f"  below {CLASSIFICATION_THRESHOLD} threshold (-> flagged uncertain) before: {were_uncertain}/{fp_count}")
        print(f"  below {CLASSIFICATION_THRESHOLD} threshold (-> flagged uncertain) after:  {now_uncertain}/{fp_count}")

    export_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = export_dir / "temperature_efficientnet_b5.json"
    calibration_path.write_text(
        json.dumps(
            {
                "backbone": "efficientnet_b5",
                "temperature": fitted_t,
                "val_nll_before": nll_before,
                "val_nll_after": nll_after,
                "test_nev_to_mel_false_positives": fp_count,
                "test_nev_to_mel_avg_confidence_before": float(conf_before.mean().item()) if fp_count else None,
                "test_nev_to_mel_avg_confidence_after": float(conf_after.mean().item()) if fp_count else None,
                "test_nev_to_mel_flagged_uncertain_before": were_uncertain,
                "test_nev_to_mel_flagged_uncertain_after": now_uncertain,
                "note": "Argmax/accuracy/recall are unchanged by temperature scaling -- this only "
                "affects reported confidence, i.e. whether DERMAVISION_CLASSIFICATION_THRESHOLD "
                "(0.65) flags a prediction as uncertain.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Calibration result saved to: {calibration_path}")


def run_ensemble_experiment(
    b3_model,
    b5_model,
    class_names: list[str],
    b3_imgsz: int,
    b5_imgsz: int,
    data_dir: Path,
    args: argparse.Namespace,
    device: str,
    export_dir: Path,
) -> None:
    import torch

    print("\n--- Experiment 2: B3 + B5 ensemble ---")
    b3_test_loader, _ = build_eval_loader(data_dir, "test", b3_imgsz, args.batch, args.workers)
    b5_test_loader, _ = build_eval_loader(data_dir, "test", b5_imgsz, args.batch, args.workers)

    b3_logits, b3_labels = collect_logits(b3_model, b3_test_loader, device)
    b5_logits, b5_labels = collect_logits(b5_model, b5_test_loader, device)

    if not torch.equal(b3_labels, b5_labels):
        raise RuntimeError(
            "B3 and B5 test-loader labels don't line up positionally -- dataset split mismatch "
            "between the two checkpoints. Re-check --data-dir / --seed."
        )

    b3_probs = torch.softmax(b3_logits, dim=1)
    b5_probs = torch.softmax(b5_logits, dim=1)

    results = {}
    results["b3_only"] = evaluate_probs(
        b3_probs, b3_labels, class_names, export_dir / "test_metrics_ensemble_b3_only.json", "B3 only (recomputed)"
    )
    results["b5_only"] = evaluate_probs(
        b5_probs, b5_labels, class_names, export_dir / "test_metrics_ensemble_b5_only.json", "B5 only (recomputed)"
    )

    weights = [float(w.strip()) for w in args.ensemble_weights.split(",") if w.strip()]
    for weight_b5 in weights:
        blended = (1 - weight_b5) * b3_probs + weight_b5 * b5_probs
        key = f"ensemble_w{weight_b5:g}"
        results[key] = evaluate_probs(
            blended,
            b3_labels,
            class_names,
            export_dir / f"test_metrics_ensemble_w{weight_b5:g}.json",
            f"Ensemble (B5 weight={weight_b5:g})",
        )

    print("\n=== Summary: melanoma<->nevus confusion by blend ===")
    print(f"{'variant':<20}{'accuracy':>10}{'mel_recall':>12}{'mel->nev':>10}{'nev->mel':>10}")
    for key, metrics in results.items():
        print(
            f"{key:<20}{metrics['accuracy']:>10.4f}{metrics['melanoma_recall']:>12.4f}"
            f"{metrics['mel_to_nev']:>10}{metrics['nev_to_mel']:>10}"
        )

    summary_path = export_dir / "ensemble_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSummary saved to: {summary_path}")


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "balanced_yolo_cls"
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export"
    b3_path = Path(args.b3_path).resolve() if args.b3_path else export_dir / "best_efficientnet_b3.pt"
    b5_path = Path(args.b5_path).resolve() if args.b5_path else export_dir / "best_efficientnet_b5.pt"

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    ensure_dataset(data_dir=data_dir, workdir=workdir, args=args)

    import torch

    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"CUDA not available, falling back to device={device}")

    b3_model, b3_classes, _, b3_imgsz = load_checkpoint_model(b3_path)
    b5_model, b5_classes, _, b5_imgsz = load_checkpoint_model(b5_path)
    if b3_classes != b5_classes:
        raise RuntimeError(f"Class order mismatch between checkpoints: B3={b3_classes} B5={b5_classes}")
    class_names = list(b3_classes)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"B3 imgsz={b3_imgsz}, B5 imgsz={b5_imgsz}")

    run_temperature_scaling_experiment(
        b5_model=b5_model,
        class_names=class_names,
        b5_imgsz=b5_imgsz,
        data_dir=data_dir,
        args=args,
        device=device,
        export_dir=export_dir,
    )

    run_ensemble_experiment(
        b3_model=b3_model,
        b5_model=b5_model,
        class_names=class_names,
        b3_imgsz=b3_imgsz,
        b5_imgsz=b5_imgsz,
        data_dir=data_dir,
        args=args,
        device=device,
        export_dir=export_dir,
    )


if __name__ == "__main__":
    main()
