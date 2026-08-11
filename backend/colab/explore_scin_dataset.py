"""Eksploracja datasetu SCIN pod kątem nowych klas (psoriasis, eczema/AZS).

Pobiera scin_cases.csv i scin_labels.csv bezpośrednio z publicznego bucketu
GCS (dostępny przez zwykłe HTTPS, bez gsutil/gcloud auth) i liczy realne
rozkłady klas oraz pokrycie metadanymi Fitzpatrick/Monk Skin Tone.

Użycie:
    python explore_scin_dataset.py
"""

import argparse
import ast

import pandas as pd

CASES_URL = "https://storage.googleapis.com/dx-scin-public-data/dataset/scin_cases.csv"
LABELS_URL = "https://storage.googleapis.com/dx-scin-public-data/dataset/scin_labels.csv"

TARGET_CONDITIONS = ["psoriasis", "eczema", "atopic dermatitis"]


def parse_weighted_labels(raw: str) -> dict[str, float]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}


def main(min_weight: float) -> None:
    print("Pobieram scin_cases.csv...")
    cases = pd.read_csv(CASES_URL)
    print(f"  {len(cases)} wierszy")

    print("Pobieram scin_labels.csv...")
    labels = pd.read_csv(LABELS_URL)
    print(f"  {len(labels)} wierszy")

    labels["weighted_labels_parsed"] = labels["weighted_skin_condition_label"].apply(
        parse_weighted_labels
    )

    for condition in TARGET_CONDITIONS:
        mask = labels["weighted_labels_parsed"].apply(
            lambda d, c=condition: any(
                c in name.lower() and weight >= min_weight for name, weight in d.items()
            )
        )
        matched = labels[mask]
        print(f"\n=== '{condition}' (waga >= {min_weight}) ===")
        print(f"Liczba przypadków: {len(matched)}")

        merged = matched.merge(cases[["case_id", "fitzpatrick_skin_type"]], on="case_id", how="left")
        print("Rozkład Fitzpatrick (dermatolog, self-report z cases.csv):")
        print(merged["fitzpatrick_skin_type"].value_counts(dropna=False).to_string())

        monk_us = matched.merge(
            cases[["case_id"]], on="case_id", how="left"
        )
        monk_counts = labels.loc[matched.index, "monk_skin_tone_label_us"].value_counts(dropna=False)
        print("Rozkład Monk Skin Tone (US):")
        print(monk_counts.to_string())

    print("\n=== Podsumowanie: brakujące/niepełne metadane wśród dopasowanych ===")
    all_matched_idx = set()
    for condition in TARGET_CONDITIONS:
        mask = labels["weighted_labels_parsed"].apply(
            lambda d, c=condition: any(
                c in name.lower() and weight >= min_weight for name, weight in d.items()
            )
        )
        all_matched_idx |= set(labels[mask].index)
    subset = labels.loc[sorted(all_matched_idx)]
    print(f"Łącznie unikalnych przypadków (psoriasis + eczema/AZS): {len(subset)}")
    print(f"Bez Fitzpatrick (dermatolog): {subset['dermatologist_fitzpatrick_skin_type_label_1'].isna().sum()}")
    print(f"Bez Monk US: {subset['monk_skin_tone_label_us'].isna().sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.3,
        help="Minimalna waga etykiety w weighted_skin_condition_label, żeby uznać przypadek za dopasowany (domyślnie 0.3)",
    )
    args = parser.parse_args()
    main(args.min_weight)
