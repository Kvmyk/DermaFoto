"""Eksploracja datasetu SCIN pod kątem nowych klas (psoriasis, eczema/AZS).

Pobiera scin_cases.csv i scin_labels.csv bezpośrednio z publicznego bucketu
GCS (dostępny przez zwykłe HTTPS, bez gsutil/gcloud auth), liczy realne
rozkłady klas i pokrycie metadanymi Fitzpatrick/Monk Skin Tone, a opcjonalnie
pobiera próbkę obrazów per klasa i sprawdza ich rozdzielczość/typ ujęcia.

Użycie:
    python explore_scin_dataset.py
    python explore_scin_dataset.py --sample-images 20 --image-dir ./scin_sample
"""

import argparse
import ast
import io
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

BASE_URL = "https://storage.googleapis.com/dx-scin-public-data/"
CASES_URL = BASE_URL + "dataset/scin_cases.csv"
LABELS_URL = BASE_URL + "dataset/scin_labels.csv"

TARGET_CONDITIONS = ["psoriasis", "eczema", "atopic dermatitis"]
IMAGE_PATH_COLUMNS = ["image_1_path", "image_2_path", "image_3_path"]
SHOT_TYPE_COLUMNS = ["image_1_shot_type", "image_2_shot_type", "image_3_shot_type"]


def parse_weighted_labels(raw: str) -> dict[str, float]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}


def match_condition(labels: pd.DataFrame, condition: str, min_weight: float) -> pd.Series:
    return labels["weighted_labels_parsed"].apply(
        lambda d, c=condition: any(
            c in name.lower() and weight >= min_weight for name, weight in d.items()
        )
    )


def print_distributions(labels: pd.DataFrame, cases: pd.DataFrame, min_weight: float) -> None:
    for condition in TARGET_CONDITIONS:
        matched = labels[match_condition(labels, condition, min_weight)]
        print(f"\n=== '{condition}' (waga >= {min_weight}) ===")
        print(f"Liczba przypadków: {len(matched)}")

        merged = matched.merge(cases[["case_id", "fitzpatrick_skin_type"]], on="case_id", how="left")
        print("Rozkład Fitzpatrick (dermatolog, self-report z cases.csv):")
        print(merged["fitzpatrick_skin_type"].value_counts(dropna=False).to_string())

        monk_counts = labels.loc[matched.index, "monk_skin_tone_label_us"].value_counts(dropna=False)
        print("Rozkład Monk Skin Tone (US):")
        print(monk_counts.to_string())

    all_matched_idx: set[int] = set()
    for condition in TARGET_CONDITIONS:
        all_matched_idx |= set(labels[match_condition(labels, condition, min_weight)].index)
    subset = labels.loc[sorted(all_matched_idx)]
    print("\n=== Podsumowanie: brakujące/niepełne metadane wśród dopasowanych ===")
    print(f"Łącznie unikalnych przypadków (psoriasis + eczema/AZS): {len(subset)}")
    print(f"Bez Fitzpatrick (dermatolog): {subset['dermatologist_fitzpatrick_skin_type_label_1'].isna().sum()}")
    print(f"Bez Monk US: {subset['monk_skin_tone_label_us'].isna().sum()}")


def sample_images(
    labels: pd.DataFrame, cases: pd.DataFrame, min_weight: float, n: int, out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for condition in TARGET_CONDITIONS:
        matched = labels[match_condition(labels, condition, min_weight)]
        if matched.empty:
            continue
        merged = matched.merge(cases, on="case_id", how="left")
        sample = merged.sample(n=min(n, len(merged)), random_state=0)

        class_dir = out_dir / condition.replace(" ", "_")
        class_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Pobieram próbkę dla '{condition}' ({len(sample)} przypadków) ===")
        widths, heights, sizes_kb = [], [], []
        shot_types: dict[str, int] = {}

        for _, row in sample.iterrows():
            image_path = next(
                (row[col] for col in IMAGE_PATH_COLUMNS if pd.notna(row.get(col))), None
            )
            if image_path is None:
                continue
            shot_type = next(
                (row[col] for col in SHOT_TYPE_COLUMNS if pd.notna(row.get(col))), "UNKNOWN"
            )
            shot_types[shot_type] = shot_types.get(shot_type, 0) + 1

            resp = session.get(BASE_URL + image_path, timeout=30)
            resp.raise_for_status()
            content = resp.content
            sizes_kb.append(len(content) / 1024)

            img = Image.open(io.BytesIO(content))
            widths.append(img.width)
            heights.append(img.height)

            dest = class_dir / f"{row['case_id']}.png"
            dest.write_bytes(content)

        if widths:
            print(f"Rozdzielczość: {min(widths)}x{min(heights)} .. {max(widths)}x{max(heights)}, "
                  f"średnio {sum(widths) // len(widths)}x{sum(heights) // len(heights)}")
            print(f"Rozmiar pliku: średnio {sum(sizes_kb) / len(sizes_kb):.0f} KB")
            print(f"Typ ujęcia: {shot_types}")
        print(f"Zapisano do: {class_dir}")


def main(min_weight: float, sample_n: int | None, image_dir: str) -> None:
    print("Pobieram scin_cases.csv...")
    cases = pd.read_csv(CASES_URL)
    print(f"  {len(cases)} wierszy")

    print("Pobieram scin_labels.csv...")
    labels = pd.read_csv(LABELS_URL)
    print(f"  {len(labels)} wierszy")

    labels["weighted_labels_parsed"] = labels["weighted_skin_condition_label"].apply(
        parse_weighted_labels
    )

    print_distributions(labels, cases, min_weight)

    if sample_n:
        sample_images(labels, cases, min_weight, sample_n, Path(image_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.3,
        help="Minimalna waga etykiety w weighted_skin_condition_label, żeby uznać przypadek za dopasowany (domyślnie 0.3)",
    )
    parser.add_argument(
        "--sample-images",
        type=int,
        default=0,
        dest="sample_n",
        help="Ile obrazów pobrać per klasa do sprawdzenia jakości (0 = pomiń, domyślnie 0)",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="./scin_sample",
        help="Katalog docelowy dla pobranych obrazów (domyślnie ./scin_sample)",
    )
    args = parser.parse_args()
    main(args.min_weight, args.sample_n, args.image_dir)
