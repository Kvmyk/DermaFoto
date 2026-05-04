"""Train YOLOv8 classification model on HAM10000 in Google Colab.

Usage in Colab:
1) Upload this script or clone repository.
2) Set Runtime -> GPU.
3) (Recommended) create Kaggle API token and upload kaggle.json in Colab.
4) Run:
   python train_ham10000_colab.py --kaggle_dataset kmader/skin-cancer-mnist-ham10000

Output:
- Best weights: /content/dermavision_ham10000/ham10000_cls/weights/best.pt
- Exported for app: /content/export/best.pt
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from ultralytics import YOLO


HAM10000_CLASS_MAP = {
    "akiec": "actinic_keratoses",
    "bcc": "basal_cell_carcinoma",
    "bkl": "benign_keratosis_like",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic_nevus",
    "vasc": "vascular_lesion",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kaggle_dataset",
        default="kmader/skin-cancer-mnist-ham10000",
        help="Kaggle dataset slug.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workdir", default="/content")
    return parser.parse_args()


def run(cmd: str) -> None:
    import subprocess

    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def ensure_kaggle_dataset(download_dir: Path, dataset_slug: str) -> Path:
    run("pip install -q kaggle")
    download_dir.mkdir(parents=True, exist_ok=True)
    run(f"kaggle datasets download -d {dataset_slug} -p {download_dir} --unzip")
    return download_dir


def find_image_root(dataset_dir: Path) -> Path:
    candidates = [
        dataset_dir / "ham10000_images_part_1",
        dataset_dir / "ham10000_images_part_2",
        dataset_dir / "HAM10000_images_part_1",
        dataset_dir / "HAM10000_images_part_2",
    ]
    if any(c.exists() for c in candidates):
        return dataset_dir
    raise FileNotFoundError("Cannot locate HAM10000 image folders in downloaded dataset")


def find_metadata_csv(dataset_dir: Path) -> Path:
    candidates = [
        dataset_dir / "HAM10000_metadata.csv",
        dataset_dir / "ham10000_metadata.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("HAM10000 metadata CSV not found")


def collect_image_paths(dataset_dir: Path) -> dict[str, Path]:
    image_paths: dict[str, Path] = {}
    for folder_name in [
        "ham10000_images_part_1",
        "ham10000_images_part_2",
        "HAM10000_images_part_1",
        "HAM10000_images_part_2",
    ]:
        folder = dataset_dir / folder_name
        if not folder.exists():
            continue
        for path in folder.glob("*.jpg"):
            image_paths[path.stem] = path
    if not image_paths:
        raise RuntimeError("No images found in HAM10000 image folders")
    return image_paths


def build_yolo_cls_dataset(
    dataset_dir: Path,
    output_root: Path,
    seed: int,
) -> Path:
    random.seed(seed)

    csv_path = find_metadata_csv(dataset_dir)
    image_paths = collect_image_paths(dataset_dir)

    df = pd.read_csv(csv_path)
    df = df[df["dx"].isin(HAM10000_CLASS_MAP.keys())].copy()
    df["class_name"] = df["dx"].map(HAM10000_CLASS_MAP)

    available_ids = set(image_paths.keys())
    df = df[df["image_id"].isin(available_ids)]

    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        random_state=seed,
        stratify=df["class_name"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=seed,
        stratify=temp_df["class_name"],
    )

    if output_root.exists():
        shutil.rmtree(output_root)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Preparing {split_name}"):
            cls = row["class_name"]
            img_id = row["image_id"]
            src = image_paths[img_id]
            dst_dir = output_root / split_name / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)

    # sanity-check one image
    sample = next((output_root / "train").rglob("*.jpg"))
    Image.open(sample).verify()

    return output_root


def train(model_data_dir: Path, workdir: Path, epochs: int, imgsz: int, batch: int) -> None:
    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=str(model_data_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(workdir / "dermavision_ham10000"),
        name="ham10000_cls",
        pretrained=True,
        optimizer="AdamW",
        workers=2,
        patience=10,
        seed=42,
        cache=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    export_dir = workdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, export_dir / "best.pt")

    print("\nTraining complete")
    print(f"Best checkpoint: {best}")
    print(f"Copy into backend as: {export_dir / 'best.pt'}")


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir)
    raw_dir = workdir / "ham10000_raw"
    prepared_dir = workdir / "ham10000_cls_dataset"

    ensure_kaggle_dataset(raw_dir, args.kaggle_dataset)
    find_image_root(raw_dir)
    build_yolo_cls_dataset(raw_dir, prepared_dir, seed=args.seed)
    train(prepared_dir, workdir, args.epochs, args.imgsz, args.batch)


if __name__ == "__main__":
    main()
