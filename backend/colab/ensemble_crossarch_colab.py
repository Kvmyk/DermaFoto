"""Post-hoc measurement (no retraining) of a two-checkpoint softmax ensemble,
for ANY pair of already-trained Stage B checkpoints, not just EfficientNet
B3+B5. Generalizes calibrate_ensemble_efficientnet_colab.py's ensemble
experiment (which hardcodes "B3"/"B5" in variable/file names) so we can
measure e.g. EfficientNet-B3 + ConvNeXt-Tiny without misleading output names.

Motivation (TODO.md, 2026-08-24/25): the deployed B3+B5 ensemble (both
EfficientNet, just different sizes) beats either alone in practice. ConvNeXt-
Tiny alone beats that same ensemble on 3/4 axes but not on
melanocytic_nevus -> melanoma (false alarms). A same-family (B3+B5) ensemble
mostly averages out size-related noise; a cross-architecture ensemble
(EfficientNet + ConvNeXt, genuinely different inductive biases: BatchNorm CNN
vs LayerNorm/large-kernel) has a real chance at more *decorrelated* errors,
which is when ensembling usually helps most. This script measures whether
that holds here, on the exact same held-out split used for every other
experiment in TODO.md -- it does not assume the answer.

Fully self-contained: paste this whole file into a single Colab cell and run
it, same convention as the other train_*_colab.py / calibrate_*_colab.py
scripts. Dataset-building code is duplicated on purpose (paste-into-one-cell
usage, not multi-file upload). Rebuilding the dataset is skipped automatically
if it already exists at --data-dir (the expected case, since both checkpoints
were trained on it already).

Does NOT do temperature scaling (that was B5-specific, already measured
separately in temperature_efficientnet_b5.json) -- just the probability-blend
sweep, generalized to arbitrary backbones.

Usage (Colab), assuming Drive already has the dataset + both checkpoints:

    sys.argv = ["ensemble_crossarch_colab.py",
                "--workdir", "/content/drive/MyDrive/dermavision_cls_repair"]
    main()

Defaults to best_efficientnet_b3.pt + best_convnext_tiny.pt; override with
--model-a-path/--model-b-path for any other pair. Exports
test_metrics_crossarch_<a>_only.json / test_metrics_crossarch_<b>_only.json /
test_metrics_crossarch_ensemble_w<weight>.json / crossarch_ensemble_summary.json
-- all distinct from the existing B3+B5 ensemble files, won't overwrite them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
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
        description="Measure a softmax-averaging ensemble of two arbitrary already-trained "
        "Stage B checkpoints (any timm backbone each), on the same held-out split."
    )
    parser.add_argument("--workdir", default="/content/dermavision_cls_repair")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Dataset dir (train/val/test subfolders). Default: <workdir>/balanced_yolo_cls",
    )
    parser.add_argument("--backend-dir", default=str(default_backend))
    parser.add_argument(
        "--model-a-path",
        default=None,
        help="First checkpoint. Default: <workdir>/export/best_efficientnet_b3.pt "
        "(falls back to --backend-dir if not found there).",
    )
    parser.add_argument(
        "--model-b-path",
        default=None,
        help="Second checkpoint. Default: <workdir>/export/best_convnext_tiny.pt "
        "(falls back to --backend-dir if not found there).",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Where to write metrics/summary JSON. Default: <workdir>/export",
    )
    parser.add_argument(
        "--ensemble-weights",
        default="0.3,0.5,0.7",
        help="Comma-separated blend weights for model B (model A weight = 1 - w).",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-install", action="store_true")
    # Dataset-build params, only used if the dataset doesn't exist yet at --data-dir.
    # Must match the values used for training both checkpoints, or the split
    # (and therefore the comparison) won't be identical.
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
    """val/ or test/ only, no augmentation."""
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


def resolve_checkpoint_path(explicit: str | None, default_name: str, export_dir: Path, backend_dir: Path) -> Path:
    if explicit:
        return Path(explicit).resolve()
    in_export = export_dir / default_name
    if in_export.exists():
        return in_export
    return backend_dir / default_name


def load_checkpoint_model(path: Path):
    import timm
    import torch

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train it first, or pass the right "
            "--model-a-path/--model-b-path."
        )
    checkpoint = torch.load(path, map_location="cpu")
    classes: list[str] = checkpoint["classes"]
    backbone = checkpoint.get("backbone", path.stem)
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


def safe_tag(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_")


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
    print(f"melanoma -> melanocytic_nevus (missed cancer): {mel_to_nev}/{sum(matrix_list[mel_idx])}")
    print(f"melanocytic_nevus -> melanoma (false alarm): {nev_to_mel}/{sum(matrix_list[nev_idx])}")
    print(f"Full report saved to: {report_path}")
    print(report_text)

    return {
        "accuracy": report_dict["accuracy"],
        "melanoma_recall": report_dict["melanoma"]["recall"],
        "mel_to_nev": mel_to_nev,
        "nev_to_mel": nev_to_mel,
    }


def run_ensemble_experiment(
    model_a,
    model_b,
    label_a: str,
    label_b: str,
    class_names: list[str],
    imgsz_a: int,
    imgsz_b: int,
    data_dir: Path,
    args: argparse.Namespace,
    device: str,
    export_dir: Path,
) -> None:
    import torch

    tag_a, tag_b = safe_tag(label_a), safe_tag(label_b)
    print(f"\n--- Cross-architecture ensemble: {label_a} + {label_b} ---")

    loader_a, _ = build_eval_loader(data_dir, "test", imgsz_a, args.batch, args.workers)
    loader_b, _ = build_eval_loader(data_dir, "test", imgsz_b, args.batch, args.workers)

    logits_a, labels_a = collect_logits(model_a, loader_a, device)
    logits_b, labels_b = collect_logits(model_b, loader_b, device)

    if not torch.equal(labels_a, labels_b):
        raise RuntimeError(
            "Model A and B test-loader labels don't line up positionally -- dataset split mismatch "
            "between the two checkpoints. Re-check --data-dir / --seed."
        )

    probs_a = torch.softmax(logits_a, dim=1)
    probs_b = torch.softmax(logits_b, dim=1)

    results = {}
    results[f"{tag_a}_only"] = evaluate_probs(
        probs_a, labels_a, class_names, export_dir / f"test_metrics_crossarch_{tag_a}_only.json",
        f"{label_a} only (recomputed)",
    )
    results[f"{tag_b}_only"] = evaluate_probs(
        probs_b, labels_b, class_names, export_dir / f"test_metrics_crossarch_{tag_b}_only.json",
        f"{label_b} only (recomputed)",
    )

    weights = [float(w.strip()) for w in args.ensemble_weights.split(",") if w.strip()]
    for weight_b in weights:
        blended = (1 - weight_b) * probs_a + weight_b * probs_b
        key = f"ensemble_w{weight_b:g}"
        results[key] = evaluate_probs(
            blended,
            labels_a,
            class_names,
            export_dir / f"test_metrics_crossarch_ensemble_w{weight_b:g}.json",
            f"Ensemble ({label_a} weight={1 - weight_b:g}, {label_b} weight={weight_b:g})",
        )

    print(f"\n=== Summary: {label_a} + {label_b} melanoma<->nevus confusion by blend ===")
    print(f"{'variant':<24}{'accuracy':>10}{'mel_recall':>12}{'mel->nev':>10}{'nev->mel':>10}")
    for key, metrics in results.items():
        print(
            f"{key:<24}{metrics['accuracy']:>10.4f}{metrics['melanoma_recall']:>12.4f}"
            f"{metrics['mel_to_nev']:>10}{metrics['nev_to_mel']:>10}"
        )

    summary_path = export_dir / "crossarch_ensemble_summary.json"
    summary_path.write_text(
        json.dumps({"model_a": label_a, "model_b": label_b, "results": results}, indent=2), encoding="utf-8"
    )
    print(f"\nSummary saved to: {summary_path}")


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workdir / "balanced_yolo_cls"
    export_dir = Path(args.export_dir).resolve() if args.export_dir else workdir / "export"
    backend_dir = Path(args.backend_dir).resolve()

    model_a_path = resolve_checkpoint_path(args.model_a_path, "best_efficientnet_b3.pt", export_dir, backend_dir)
    model_b_path = resolve_checkpoint_path(args.model_b_path, "best_convnext_tiny.pt", export_dir, backend_dir)

    ensure_python_packages(args.no_install)
    set_seed(args.seed)

    ensure_dataset(data_dir=data_dir, workdir=workdir, args=args)

    import torch

    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"CUDA not available, falling back to device={device}")

    model_a, classes_a, backbone_a, imgsz_a = load_checkpoint_model(model_a_path)
    model_b, classes_b, backbone_b, imgsz_b = load_checkpoint_model(model_b_path)
    if classes_a != classes_b:
        raise RuntimeError(f"Class order mismatch between checkpoints: A={classes_a} B={classes_b}")
    class_names = list(classes_a)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Model A: {model_a_path.name} (backbone={backbone_a}, imgsz={imgsz_a})")
    print(f"Model B: {model_b_path.name} (backbone={backbone_b}, imgsz={imgsz_b})")

    run_ensemble_experiment(
        model_a=model_a,
        model_b=model_b,
        label_a=backbone_a,
        label_b=backbone_b,
        class_names=class_names,
        imgsz_a=imgsz_a,
        imgsz_b=imgsz_b,
        data_dir=data_dir,
        args=args,
        device=device,
        export_dir=export_dir,
    )


if __name__ == "__main__":
    main()
