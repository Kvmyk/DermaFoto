"""Repair DermaVision lesion classifier with HAM10000 + ISIC 2019.

Run in Google Colab or on a GPU machine:
    python train_balanced_ham_isic_colab.py

What it does:
1) Downloads concrete Kaggle sources:
   - kmader/skin-cancer-mnist-ham10000
   - andrewmvd/isic-2019
2) Builds a YOLO classification dataset with the 7 app-supported classes.
3) Reduces the nevus bias by capping validation/test counts and oversampling
   rare training classes to a common target.
4) Trains YOLOv8 classification and exports best_ham.pt.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


HAM10000_SLUG = "kmader/skin-cancer-mnist-ham10000"
ISIC_2019_SLUG = "andrewmvd/isic-2019"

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
        description="Download HAM10000 + ISIC 2019, build a balanced dataset, train best_ham.pt."
    )
    parser.add_argument("--workdir", default="/content/dermavision_cls_repair")
    parser.add_argument("--backend-dir", default=str(default_backend))
    # Defaults tuned for Colab free T4 (~3-5 min training).
    # Increase epochs/imgsz/target-train-per-class for higher accuracy at the cost of time.
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--target-train-per-class", type=int, default=1200)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    parser.add_argument("--max-test-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="yolov8n-cls.pt")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--no-install", action="store_true")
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
    packages = [
        "kaggle",
        "pandas",
        "scikit-learn",
        "tqdm",
        "pillow",
        "ultralytics",
        "pyyaml",
    ]
    run([sys.executable, "-m", "pip", "install", "-q", *packages])


def ensure_kaggle_token() -> None:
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
                Sample(
                    path=path,
                    class_name=class_name,
                    source="ham10000",
                    key=f"ham10000:{image_id}",
                )
            )
    return samples


def collect_isic2019_from_csv(root: Path) -> list[Sample]:
    import pandas as pd

    candidates = sorted(root.rglob("*GroundTruth*.csv")) + sorted(
        root.rglob("*groundtruth*.csv")
    )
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
                Sample(
                    path=path,
                    class_name=class_name,
                    source="isic2019",
                    key=f"isic2019:{image_id}",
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
            samples.append(
                Sample(
                    path=path,
                    class_name=class_name,
                    source="isic2019",
                    key=f"isic2019:{path.stem}",
                )
            )
    return samples


def collect_isic2019(root: Path) -> list[Sample]:
    samples = collect_isic2019_from_csv(root)
    if samples:
        return samples
    return collect_isic2019_from_folders(root)


def dedupe_samples(samples: list[Sample]) -> list[Sample]:
    deduped: dict[tuple[str, str], Sample] = {}
    source_priority = {"isic2019": 0, "ham10000": 1}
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
    class_samples: list[Sample],
    max_val: int,
    max_test: int,
    rng: random.Random,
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


def copy_sample(sample: Sample, destination_dir: Path, suffix: str = "") -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    dst_name = f"{sample.path.stem}{suffix}{sample.path.suffix.lower()}"
    shutil.copy2(sample.path, destination_dir / dst_name)


def build_yolo_dataset(
    samples: list[Sample],
    output_dir: Path,
    target_train_per_class: int,
    max_val_per_class: int,
    max_test_per_class: int,
    seed: int,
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
            class_samples,
            max_val=max_val_per_class,
            max_test=max_test_per_class,
            rng=rng,
        )

        for split_name, split_samples in (
            ("val", val),
            ("test", test),
        ):
            for sample in tqdm(
                split_samples,
                desc=f"Copy {split_name}/{class_name}",
                leave=False,
            ):
                copy_sample(sample, output_dir / split_name / class_name)

        if len(train) >= target_train_per_class:
            selected_train = train[:target_train_per_class]
        else:
            selected_train = train[:]
            while len(selected_train) < target_train_per_class:
                selected_train.append(rng.choice(train))

        seen_names: dict[str, int] = {}
        for sample in tqdm(
            selected_train,
            desc=f"Copy train/{class_name}",
            leave=False,
        ):
            count = seen_names.get(sample.path.stem, 0)
            seen_names[sample.path.stem] = count + 1
            suffix = "" if count == 0 else f"__dup{count:04d}"
            copy_sample(sample, output_dir / "train" / class_name, suffix=suffix)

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
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("\nDataset manifest:")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def train_classifier(
    data_dir: Path,
    workdir: Path,
    backend_dir: Path,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    workers: int,
    seed: int,
) -> None:
    from ultralytics import YOLO

    model = YOLO(model_name)
    results = model.train(
        data=str(data_dir),
        task="classify",
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(workdir / "runs"),
        name="balanced_ham_isic_cls",
        pretrained=True,
        optimizer="AdamW",
        lr0=5e-4,
        weight_decay=1e-4,
        dropout=0.2,
        workers=workers,
        patience=8,
        seed=seed,
        cache=True,
        verbose=True,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    export_dir = workdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, export_dir / "best_ham.pt")

    backend_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, backend_dir / "best_ham.pt")

    print("\nTraining complete")
    print(f"Best checkpoint: {best_path}")
    print(f"Exported copy: {export_dir / 'best_ham.pt'}")
    print(f"Backend copy: {backend_dir / 'best_ham.pt'}")


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    backend_dir = Path(args.backend_dir).resolve()
    raw_dir = workdir / "raw"
    ham_dir = raw_dir / "ham10000"
    isic_dir = raw_dir / "isic2019"
    yolo_data_dir = workdir / "balanced_yolo_cls"

    ensure_python_packages(args.no_install)
    ensure_kaggle_token()

    if not args.skip_download:
        download_kaggle_dataset(HAM10000_SLUG, ham_dir, "HAM10000_metadata.csv")
        download_kaggle_dataset(ISIC_2019_SLUG, isic_dir, "*GroundTruth*.csv")

    ham_samples = collect_ham10000(ham_dir)
    isic_samples = collect_isic2019(isic_dir)
    all_samples = dedupe_samples(ham_samples + isic_samples)

    print(f"HAM10000 samples: {len(ham_samples)}")
    print(f"ISIC 2019 samples: {len(isic_samples)}")
    print(f"Combined deduped samples: {len(all_samples)}")

    build_yolo_dataset(
        samples=all_samples,
        output_dir=yolo_data_dir,
        target_train_per_class=args.target_train_per_class,
        max_val_per_class=args.max_val_per_class,
        max_test_per_class=args.max_test_per_class,
        seed=args.seed,
    )

    train_classifier(
        data_dir=yolo_data_dir,
        workdir=workdir,
        backend_dir=backend_dir,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
