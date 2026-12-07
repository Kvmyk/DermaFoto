"""Build the ISIC Archive selection manifest for Stage B run 4 (metadata only, runs locally).

Why (TODO.md, 2026-09-14): runs 1-3 showed the classifier overfits the few unique
training lesions; the ISIC Archive has 2-5x more unique lesions per class. Before
downloading any pixels, this script picks exactly which archive photos to add and
keeps everything needed to add them without leakage.

What it does:
1. Downloads (or reuses, with --metadata-dir) metadata for all dermoscopic archive
   images plus the "Challenge 2019: Training" collection, which is exactly the
   ISIC 2019 data runs 1-3 already use. API pages hold 100 records (~30 min).
2. Maps the archive taxonomy to the 7 app classes, following the HAM10000 class
   definitions. Verified on run 3's test photos: 1111/1125 (98.8%) agree with our
   labels; the 14 disagreements are HAM "akiec" photos the archive now calls SCC.
3. Applies the selection decisions made with the user (2026-09-14):
   - all licenses (CC-0, CC-BY, CC-BY-NC; 89% of the current data is already CC-BY-NC,
     and the project is a non-commercial engineering thesis),
   - squamous cell carcinoma in situ is NOT added to actinic_keratoses,
   - "single contributor clinical assessment" labels are dropped; photos with no
     confirmation type are dropped for melanocytic_nevus only (plenty of nevi; keeps
     rare classes), histopathology / confocal / serial imaging / expert consensus kept,
   - at most 12,000 new nevus photos, one photo per lesion first.
4. Writes two gzip CSVs:
   - isic_archive_new_images.csv.gz: photos to add (isic_id, class, lesion_id,
     patient_id, license, attribution, confirmation, diagnosis, pixels, url)
   - isic_archive_current_images.csv.gz: archive metadata for the ISIC 2019 photos we
     already have, so the Colab script can regroup all photos by archive lesion_id
     and keep new photos of val/test lesions out of training.

Usage (from backend/colab/):
    python build_isic_archive_manifest.py --output-dir data
    python build_isic_archive_manifest.py --metadata-dir <folder with jsonl> --output-dir data
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.isic-archive.com/api/v2/images/search/"
CHALLENGE_2019_TRAINING_COLLECTION = 65
IMAGE_URL = "https://isic-archive.s3.amazonaws.com/images/{isic_id}.jpg"

# diagnosis_3 -> app class (HAM10000 definitions: bkl = seborrheic keratosis, solar lentigo,
# lichen planus-like keratosis; vasc = angiomas, angiokeratomas, pyogenic granulomas, haemorrhage).
DIAGNOSIS_3_MAP = {
    "Nevus": "melanocytic_nevus",
    "Melanoma, NOS": "melanoma",
    "Melanoma in situ": "melanoma",
    "Melanoma Invasive": "melanoma",
    "Basal cell carcinoma": "basal_cell_carcinoma",
    "Solar or actinic keratosis": "actinic_keratoses",
    "Seborrheic keratosis": "benign_keratosis_like",
    "Solar lentigo": "benign_keratosis_like",
    "Lichen planus like keratosis": "benign_keratosis_like",
    "Pigmented benign keratosis": "benign_keratosis_like",
    "Dermatofibroma": "dermatofibroma",
}
# ISIC 2019's own VASC photos only carry diagnosis_2, so vascular lesions are mapped at that level.
VASCULAR_DIAGNOSIS_2 = "Benign soft tissue proliferations - Vascular"
VASCULAR_DIAGNOSIS_3 = {"Hemangioma", "Angiokeratoma", "Pyogenic granuloma", "Hemorrhage"}

DROPPED_CONFIRMATION = {"single contributor clinical assessment"}
NEVUS_CAP = 12_000
SEED = 42


def fetch_all(params: dict, out: Path) -> None:
    url = API + "?" + urllib.parse.urlencode({**params, "limit": 100})
    n = 0
    with out.open("w", encoding="utf-8") as handle:
        while url:
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(url, timeout=120) as response:
                        page = json.load(response)
                    break
                except Exception as exc:  # transient API errors
                    print(f"retry {attempt}: {exc}", file=sys.stderr)
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"failed: {url}")
            for record in page["results"]:
                metadata = record.get("metadata", {})
                handle.write(json.dumps({
                    "isic_id": record["isic_id"],
                    "license": record.get("copyright_license"),
                    "attribution": record.get("attribution"),
                    **metadata.get("acquisition", {}),
                    **metadata.get("clinical", {}),
                }) + "\n")
                n += 1
            url = page.get("next")
            if n % 5000 < 100:
                print(f"{out.name}: {n}", file=sys.stderr)


def app_class(row: pd.Series) -> str | None:
    mapped = DIAGNOSIS_3_MAP.get(row["diagnosis_3"])
    if mapped:
        return mapped
    if row["diagnosis_2"] == VASCULAR_DIAGNOSIS_2 and (pd.isna(row["diagnosis_3"]) or row["diagnosis_3"] in VASCULAR_DIAGNOSIS_3):
        return "vascular_lesion"
    return None


def cap_nevi(nevi: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Up to `cap` photos, taking one photo per lesion before a second photo of any lesion."""
    rng = random.Random(SEED)
    groups: dict[str, list[int]] = {}
    for index, lesion in zip(nevi.index, nevi["lesion_id"]):
        groups.setdefault(lesion if isinstance(lesion, str) else f"img:{index}", []).append(index)
    order = list(groups.values())
    rng.shuffle(order)
    for members in order:
        rng.shuffle(members)
    chosen: list[int] = []
    depth = 0
    while len(chosen) < cap and any(len(m) > depth for m in order):
        for members in order:
            if len(members) > depth:
                chosen.append(members[depth])
                if len(chosen) == cap:
                    break
        depth += 1
    return nevi.loc[chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata-dir", default=None, help="Reuse dermoscopic.jsonl + collection_challenge2019_train.jsonl.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--nevus-cap", type=int, default=NEVUS_CAP)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else output_dir / "isic_metadata_raw"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    dermoscopic_path = metadata_dir / "dermoscopic.jsonl"
    challenge_path = metadata_dir / "collection_challenge2019_train.jsonl"
    if not dermoscopic_path.exists():
        fetch_all({"query": "image_type:dermoscopic"}, dermoscopic_path)
    if not challenge_path.exists():
        fetch_all({"collections": str(CHALLENGE_2019_TRAINING_COLLECTION)}, challenge_path)

    derm = pd.read_json(dermoscopic_path, lines=True)
    current_ids = set(pd.read_json(challenge_path, lines=True)["isic_id"])
    for column in ("lesion_id", "patient_id", "diagnosis_2", "diagnosis_3", "diagnosis_confirm_type", "pixels_x", "pixels_y"):
        if column not in derm:
            derm[column] = None
    derm["class"] = derm.apply(app_class, axis=1)
    print(f"dermoscopic archive photos: {len(derm)}; already in ISIC 2019 training: {derm['isic_id'].isin(current_ids).sum()}")

    columns = ["isic_id", "class", "lesion_id", "patient_id", "license", "attribution",
               "diagnosis_confirm_type", "diagnosis_2", "diagnosis_3", "pixels_x", "pixels_y"]
    current = derm[derm["isic_id"].isin(current_ids)][columns]
    current.to_csv(output_dir / "isic_archive_current_images.csv.gz", index=False, compression="gzip")

    new = derm[~derm["isic_id"].isin(current_ids) & derm["class"].notna()].copy()
    before = new["class"].value_counts()
    new = new[~new["diagnosis_confirm_type"].isin(DROPPED_CONFIRMATION)]
    new = new[~((new["class"] == "melanocytic_nevus") & new["diagnosis_confirm_type"].isna())]
    nevi = cap_nevi(new[new["class"] == "melanocytic_nevus"], args.nevus_cap)
    selected = pd.concat([new[new["class"] != "melanocytic_nevus"], nevi]).sort_values("isic_id")
    selected["url"] = selected["isic_id"].map(lambda i: IMAGE_URL.format(isic_id=i))
    selected[columns + ["url"]].to_csv(output_dir / "isic_archive_new_images.csv.gz", index=False, compression="gzip")

    summary = pd.DataFrame({
        "mapped_new": before,
        "selected": selected["class"].value_counts(),
        "selected_lesions": selected.assign(g=selected["lesion_id"].fillna(selected["isic_id"])).groupby("class")["g"].nunique(),
        "selected_with_lesion_id": selected.groupby("class")["lesion_id"].apply(lambda s: s.notna().sum()),
    }).fillna(0).astype(int)
    print(summary.to_string())
    print(f"selected total: {len(selected)}")
    print("licenses:", selected["license"].value_counts().to_dict())
    print("confirmation:", selected["diagnosis_confirm_type"].fillna("unknown").value_counts().to_dict())
    print(f"wrote {output_dir / 'isic_archive_new_images.csv.gz'} and {output_dir / 'isic_archive_current_images.csv.gz'}")


if __name__ == "__main__":
    main()
