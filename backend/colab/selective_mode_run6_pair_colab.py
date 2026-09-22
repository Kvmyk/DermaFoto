"""Tryb selektywny (odmowa odpowiedzi) dla pary wdrożeniowej z runu 6.

Po co to jest
------------
Run 6 zapisał w `test_predictions.csv` / `val_predictions.csv` pełne wektory
siedmiu prawdopodobieństw tylko dla zestawu trzech ziaren. Dla pary
wdrożeniowej (ConvNeXt-Small `cn42` + EfficientNet-B3) są tam wyłącznie
`p_malignant` i `p_melanoma`, więc nie da się z nich odtworzyć pewności modelu,
czyli największego z siedmiu prawdopodobieństw. Ten skrypt dolicza brakujący
kawałek: przepuszcza zbiór walidacyjny i testowy przez oba checkpointy, uśrednia
rozkłady po równo (tak jak backend w trybie `ensemble`) i liczy krzywą
pokrycie-trafność.

Zasada pomiaru (ważna dla pracy): **próg pewności jest wyznaczany na zbiorze
walidacyjnym**, a następnie stosowany na teście bez zmian. Dobranie progu tak,
żeby odciąć równo 10% zdjęć testowych, byłoby strojeniem na teście.

Skrypt nic nie trenuje i niczego nie wybiera na teście. Potrzebuje obu checkpointów
oraz zdjęć val/test, a gdy ich nie ma - bo sesja Colaba czyści `/content` - odtwarza
je sam: same val i test (~2500 zdjęć), kodem runu 6, bez archiwum ISIC, które
trafiało wyłącznie do treningu. Odtworzone zdjęcia lądują na Drive jako
`valtest_run6.tar`, więc następnym razem wystarczy je rozpakować. Odtwarzanie
wyłącza `--no-rebuild`.

Użycie w Colabie
----------------
    !python selective_mode_run6_pair_colab.py

Domyślne ścieżki są takie jak w `train_run6_seeds_fixres_colab.py`: zbiór w
`/content/dermavision_lesion_grouped/lesion_grouped_v4_cls`, checkpointy w
`/content/drive/MyDrive/dermavision_lesion_grouped/export_v6` (B3 szukany także
w `export_v5`, bo run 6 go nie trenował). Inaczej ułożone Drive: `--drive-root`,
a pojedyncze foldery `--data-dir`, `--export-dir`, `--predictions-dir`.

Plik da się też wkleić w całości do komórki Colaba - wtedy działa na domyślnych
ścieżkach.

Wyjście: `selective_mode_summary.json` w `--out-dir` plus wydruk tabel.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

CLASSES = tuple(
    sorted(
        (
            "actinic_keratoses",
            "basal_cell_carcinoma",
            "benign_keratosis_like",
            "dermatofibroma",
            "melanocytic_nevus",
            "melanoma",
            "vascular_lesion",
        )
    )
)  # kolejność ImageFolder / checkpointu, tak jak w runie 6

MALIGNANT = ("melanoma", "basal_cell_carcinoma")

# Ten sam korzeń na Drive co w train_run6_seeds_fixres_colab.py.
DRIVE_ROOT = "/content/drive/MyDrive/dermavision_lesion_grouped"

# Skład pary wdrożeniowej: (kandydaci na nazwę pliku, waga). B3 nie był w runie 6
# trenowany od nowa, więc leży raz pod nazwą z runu 6, raz pod nazwą z runu 5.
PAIR = (
    (("best_cn42_run6.pt",), 0.5),
    (("best_b3_run6.pt", "best_efficientnet_b3_run5.pt"), 0.5),
)

COVERAGE_TARGETS = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="/content/dermavision_lesion_grouped/lesion_grouped_v4_cls")
    parser.add_argument("--drive-root", default=DRIVE_ROOT,
                        help="Korzeń runu 6 na Drive; z niego biorą się export_v6 i export_v5.")
    parser.add_argument("--export-dir", default=None,
                        help="Folder z checkpointami pary (domyślnie <drive-root>/export_v6).")
    parser.add_argument("--run5-dir", default=None,
                        help="Zapas dla B3, który nie był w runie 6 trenowany (domyślnie <drive-root>/export_v5).")
    parser.add_argument("--predictions-dir", default=None,
                        help="Folder z val_predictions.csv i test_predictions.csv (domyślnie --export-dir).")
    parser.add_argument("--out-dir", default=None, help="Gdzie zapisać podsumowanie (domyślnie --export-dir).")
    parser.add_argument("--rebuild", action="store_true",
                        help="Domyślne zachowanie, przyjmowane dla zgodności ze starszymi wywołaniami.")
    parser.add_argument("--no-rebuild", action="store_true",
                        help="Nie odtwarzaj zdjęć val/test; przerwij, jeśli ich nie ma. Domyślnie skrypt "
                             "odtwarza je sam z Kaggle, bez archiwum ISIC, które trafiało tylko do treningu.")
    parser.add_argument("--rebuild-dir", default=None,
                        help="Dokąd zapisać odtworzone val/test (domyślnie <workdir>/valtest_run6). Celowo NIE "
                             "jest to katalog pełnego zbioru, żeby nie podstawić runowi 6 niekompletnych danych.")
    parser.add_argument("--workdir", default="/content/dermavision_lesion_grouped")
    parser.add_argument("--raw-dir", default=None, help="Domyślnie <workdir>/raw (dzielony z runami 1-6).")
    parser.add_argument("--valtest-tar", default=None,
                        help="Archiwum odtworzonych zdjęć na Drive (domyślnie <drive-root>/valtest_run6.tar). "
                             "Jeśli istnieje, jest rozpakowywane zamiast pobierania z Kaggle; po odtworzeniu "
                             "jest zapisywane, żeby następnym razem nie płacić za to ponownie.")
    parser.add_argument("--skip-download", action="store_true",
                        help="Surowe zbiory są już w --raw-dir.")
    parser.add_argument("--run6-script", default=None,
                        help="Domyślnie train_run6_seeds_fixres_colab.py obok tego pliku.")
    parser.add_argument("--resize-to", type=int, default=448, help="Dłuższy bok zapisywanych zdjęć, jak w runie 6.")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Domyślnie brany z checkpointu każdego modelu.")
    # `parse_known_args`, żeby dało się wkleić cały plik do komórki Colaba: Jupyter
    # uruchamia kernel z własnym `-f kernel.json`, którego argparse nie zna.
    args, unknown = parser.parse_known_args()
    unexpected = [a for a in unknown if a.startswith("--")]
    if unexpected:
        parser.error(f"nieznane argumenty: {' '.join(unexpected)}")
    return args


def locate_run6_script(args) -> Path:
    """Skrypt runu 6: podany wprost, obok tego pliku, albo w katalogu roboczym.

    `__file__` nie istnieje, gdy ktoś wkleja ten plik do komórki Colaba, stąd obejście.
    """
    if args.run6_script:
        return Path(args.run6_script)
    name = "train_run6_seeds_fixres_colab.py"
    here = Path(globals()["__file__"]).parent if "__file__" in globals() else Path.cwd()
    for candidate in (here / name, Path.cwd() / name, Path("/content") / name):
        if candidate.exists():
            return candidate
    return here / name


def load_run6_module(path: Path):
    """Skrypt runu 6 jako moduł: ten sam kod zbiera dane i dzieli je na podzbiory."""
    import importlib.util
    import sys

    if not path.exists():
        raise RuntimeError(f"nie znalazłem {path}; wskaż go przez --run6-script")
    spec = importlib.util.spec_from_file_location("train_run6_seeds_fixres_colab", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # żeby moduł dał się zaimportować z wątków
    spec.loader.exec_module(module)          # main() się nie uruchomi, bo __name__ != "__main__"
    return module


def write_one(job: tuple[str, str, int]) -> None:
    """Jak `_write_one` w runie 6: ten sam rozmiar i ta sama jakość JPEG."""
    from PIL import Image

    src, dst, resize_to = job
    with Image.open(src) as img:
        img = img.convert("RGB")
        if max(img.size) > resize_to:
            img.thumbnail((resize_to, resize_to), Image.LANCZOS)
        img.save(dst, "JPEG", quality=92)


def rebuild_val_test(target: Path, args) -> None:
    """Odtwarza wyłącznie zdjęcia val i test, przez kod runu 6.

    Zdjęcia z archiwum ISIC trafiały w runie 6 tylko do treningu, więc val i test
    odtwarzają się z samych HAM10000, ISIC 2019 i PAD-UFES-20, bez archiwum i bez
    manifestu. Podział jest deterministyczny (ziarno 42), a skrypt dodatkowo sprawdza,
    czy odtworzone podzbiory zgadzają się co do zdjęcia z listami w CSV runu 6.
    """
    from multiprocessing.pool import ThreadPool

    from tqdm import tqdm

    run6 = load_run6_module(locate_run6_script(args))

    workdir = Path(args.workdir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else workdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("pobieram surowe zbiory (archiwum ISIC nie jest potrzebne)")
    run6.ensure_raw_datasets(raw_dir, args.skip_download)
    ham = run6.collect_ham10000(raw_dir / "ham10000")
    isic = run6.collect_isic2019(raw_dir / "isic2019")
    pad = run6.collect_pad_ufes20(raw_dir / "pad_ufes20")
    samples = run6.dedupe_samples(ham + isic + pad)
    lookup = run6.build_group_lookup(ham, isic, pad)
    print(f"HAM10000: {len(ham)}, ISIC 2019: {len(isic)}, PAD-UFES-20: {len(pad)}, po deduplikacji: {len(samples)}")

    split_config = run6.RUN1_SPLIT
    membership, _ = run6.assign_splits(
        samples, lookup, split_config["seed"], split_config["max_val"], split_config["max_test"], None
    )

    by_key = {s.key: s for s in samples}
    jobs = []
    for key, split in membership.items():
        if split not in ("val", "test"):
            continue
        sample = by_key[key]
        destination = target / split / sample.class_name
        destination.mkdir(parents=True, exist_ok=True)
        jobs.append((str(sample.path), str(destination / f"{sample.path.stem}.jpg"), args.resize_to))

    with ThreadPool(max(1, args.workers * 2)) as pool:
        for _ in tqdm(pool.imap_unordered(write_one, jobs, chunksize=16), total=len(jobs), desc="Zapisuję val/test"):
            pass
    print(f"odtworzono {len(jobs)} zdjęć w {target}")


def has_photos(directory: Path, probes: list[tuple[str, str]]) -> bool:
    return all((directory / split / f"{item_id}.jpg").exists() for split, item_id in probes)


def resolve_photo_dir(args, drive_root: Path, probes: list[tuple[str, str]]) -> Path:
    """Katalog ze zdjęciami val/test: gotowy, z archiwum na Drive, albo odtworzony."""
    import shutil
    import tarfile

    data_dir = Path(args.data_dir)
    rebuild_dir = Path(args.rebuild_dir) if args.rebuild_dir else Path(args.workdir) / "valtest_run6"
    tar_path = Path(args.valtest_tar) if args.valtest_tar else drive_root / "valtest_run6.tar"

    for candidate in (data_dir, rebuild_dir):
        if has_photos(candidate, probes):
            print(f"zdjęcia: {candidate}")
            return candidate

    if tar_path.exists():
        print(f"rozpakowuję {tar_path} do {rebuild_dir}")
        rebuild_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as archive:
            archive.extractall(rebuild_dir)
        if has_photos(rebuild_dir, probes):
            print(f"zdjęcia: {rebuild_dir}")
            return rebuild_dir
        print("archiwum nie zawiera kompletu zdjęć, odtwarzam od zera")

    if args.no_rebuild:
        raise RuntimeError(
            f"brak zdjęć val/test w {data_dir} ani w {rebuild_dir}, brak też {tar_path}, "
            "a podano --no-rebuild."
        )
    print("nie ma zdjęć val/test - odtwarzam je (potrzebny token Kaggle w /root/.kaggle/kaggle.json)")

    if rebuild_dir.exists():
        shutil.rmtree(rebuild_dir)
    rebuild_val_test(rebuild_dir, args)
    if not has_photos(rebuild_dir, probes):
        raise RuntimeError(f"odtworzenie nie dało zdjęć oczekiwanych przez CSV runu 6 (sprawdzone w {rebuild_dir})")

    try:
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w") as archive:
            for split in ("val", "test"):
                archive.add(rebuild_dir / split, arcname=split)
        print(f"zapisałem {tar_path} - następnym razem nie trzeba już pobierać z Kaggle")
    except OSError as error:                       # brak Drive albo miejsca: nie blokuje pomiaru
        print(f"nie udało się zapisać {tar_path}: {error}")
    return rebuild_dir


def read_subsets(path: Path) -> list[dict]:
    """Wiersze CSV z predykcjami runu 6: id, true_class i flagi podzbiorów."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"{path}: pusty plik")
    return rows


def truthy(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


class ListDataset:
    """Zdjęcia wskazane wprost po `class/stem`, w kolejności z CSV."""

    def __init__(self, data_dir: Path, split: str, ids: list[str], transform):
        self.paths = [data_dir / split / f"{item_id}.jpg" for item_id in ids]
        self.transform = transform
        missing = [p for p in self.paths if not p.exists()]
        if missing:
            raise RuntimeError(f"brak {len(missing)} zdjęć, pierwsze: {missing[0]}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        from PIL import Image

        with Image.open(self.paths[index]) as img:
            return self.transform(img.convert("RGB")), index


def eval_transform(imgsz: int):
    """Identyczne z backend/main.py i z runem 6."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_model(path: Path):
    import timm
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    classes = tuple(checkpoint["classes"])
    if classes != CLASSES:
        raise RuntimeError(f"{path.name}: inna kolejność klas {classes}")
    model = timm.create_model(checkpoint["backbone"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, int(checkpoint.get("imgsz", 384))


def probabilities(model, data_dir: Path, split: str, ids: list[str], imgsz: int, args):
    """Softmax na zbiorze `ids`, w ich kolejności."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)

    loader = DataLoader(
        ListDataset(data_dir, split, ids, eval_transform(imgsz)),
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device == "cuda",
    )

    out = np.zeros((len(ids), len(CLASSES)), dtype=np.float64)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            if device == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)
            probs = torch.softmax(model(images).float(), dim=1).cpu().numpy()
            out[indices.numpy()] = probs
    model.to("cpu")
    return out


def find_checkpoint(candidates: tuple[str, ...], directories: list[Path]) -> Path:
    for directory in directories:
        for name in candidates:
            if (directory / name).exists():
                return directory / name
    searched = ", ".join(str(d) for d in directories)
    raise RuntimeError(f"nie znalazłem żadnego z {candidates} w: {searched}")


def pair_probabilities(data_dir: Path, directories: list[Path], split: str, ids: list[str], args):
    import numpy as np

    total = np.zeros((len(ids), len(CLASSES)), dtype=np.float64)
    for candidates, weight in PAIR:
        path = find_checkpoint(candidates, directories)
        model, imgsz = load_model(path)
        imgsz = args.imgsz or imgsz
        print(f"  {path.name} ({imgsz} px, waga {weight})")
        total += weight * probabilities(model, data_dir, split, ids, imgsz, args)
        del model
    return total / sum(weight for _, weight in PAIR)


def balanced_accuracy(preds: list[str], truth: list[str]) -> float:
    per_class = {}
    for p, t in zip(preds, truth):
        hit, total = per_class.get(t, (0, 0))
        per_class[t] = (hit + int(p == t), total + 1)
    return sum(hit / total for hit, total in per_class.values()) / len(per_class)


def main() -> None:
    import numpy as np

    args = parse_args()
    drive_root = Path(args.drive_root)
    export_dir = Path(args.export_dir) if args.export_dir else drive_root / "export_v6"
    run5_dir = Path(args.run5_dir) if args.run5_dir else drive_root / "export_v5"
    # B3 nie był w runie 6 trenowany, więc jego plik może leżeć w export_v6 albo export_v5.
    checkpoint_dirs = [export_dir] + ([run5_dir] if run5_dir != export_dir else [])
    predictions_dir = Path(args.predictions_dir) if args.predictions_dir else export_dir
    out_dir = Path(args.out_dir) if args.out_dir else export_dir
    print(f"checkpointy szukane w: {', '.join(str(d) for d in checkpoint_dirs)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_rows = read_subsets(predictions_dir / "val_predictions.csv")
    test_rows = read_subsets(predictions_dir / "test_predictions.csv")

    # Podzbiory dokładnie takie jak w runie 6.
    val_rows = [r for r in val_rows if truthy(r.get("clean"))]
    test_rows = [r for r in test_rows if truthy(r.get("primary"))]
    print(f"walidacja czysta n={len(val_rows)}, test podstawowy n={len(test_rows)}")

    data_dir = resolve_photo_dir(args, drive_root, [("val", val_rows[0]["id"]), ("test", test_rows[0]["id"])])

    print("liczę rozkłady pary na walidacji:")
    val_probs = pair_probabilities(data_dir, checkpoint_dirs, "val", [r["id"] for r in val_rows], args)
    print("liczę rozkłady pary na teście:")
    test_probs = pair_probabilities(data_dir, checkpoint_dirs, "test", [r["id"] for r in test_rows], args)

    def decide(probs):
        index = probs.argmax(axis=1)
        return [CLASSES[i] for i in index], probs.max(axis=1)

    val_pred, val_conf = decide(val_probs)
    test_pred, test_conf = decide(test_probs)
    val_truth = [r["true_class"] for r in val_rows]
    test_truth = [r["true_class"] for r in test_rows]

    val_ok = np.array([p == t for p, t in zip(val_pred, val_truth)])
    test_ok = np.array([p == t for p, t in zip(test_pred, test_truth)])

    summary: dict = {
        "pair": [{"checkpoint": candidates[0], "weight": weight} for candidates, weight in PAIR],
        "val": {"n": len(val_rows), "accuracy": float(val_ok.mean()),
                "balanced_accuracy": balanced_accuracy(val_pred, val_truth)},
        "test": {"n": len(test_rows), "accuracy": float(test_ok.mean()),
                 "balanced_accuracy": balanced_accuracy(test_pred, test_truth)},
        "coverage": [],
    }
    print(f"\nwalidacja: accuracy {summary['val']['accuracy']:.4f}, "
          f"balanced {summary['val']['balanced_accuracy']:.4f}")
    print(f"test:      accuracy {summary['test']['accuracy']:.4f}, "
          f"balanced {summary['test']['balanced_accuracy']:.4f}\n")

    print("cel pokrycia | próg z walidacji | pokrycie na teście | accuracy | balanced")
    for target in COVERAGE_TARGETS:
        threshold = float(np.quantile(val_conf, 1.0 - target)) if target < 1.0 else 0.0
        answered = test_conf >= threshold
        kept_pred = [p for p, keep in zip(test_pred, answered) if keep]
        kept_truth = [t for t, keep in zip(test_truth, answered) if keep]
        deferred = [r for r, keep in zip(test_rows, answered) if not keep]

        row = {
            "coverage_target": target,
            "threshold_from_val": threshold,
            "test_coverage": float(answered.mean()),
            "n_answered": int(answered.sum()),
            "accuracy": float(test_ok[answered].mean()),
            "balanced_accuracy": balanced_accuracy(kept_pred, kept_truth),
            "deferred_by_class": dict(Counter(r["true_class"] for r in deferred)),
        }

        # Bezpieczeństwo: co się dzieje z czerniakiem po odesłaniu części zdjęć.
        melanoma_all = [i for i, t in enumerate(test_truth) if t == "melanoma"]
        answered_mel = [i for i in melanoma_all if answered[i]]
        row["melanoma"] = {
            "n": len(melanoma_all),
            "n_answered": len(answered_mel),
            "n_deferred": len(melanoma_all) - len(answered_mel),
            "recall_answered": (sum(1 for i in answered_mel if test_pred[i] == "melanoma")
                                / max(len(answered_mel), 1)),
            "missed_and_answered": sum(1 for i in answered_mel if test_pred[i] != "melanoma"),
            "missed_at_full_coverage": sum(1 for i in melanoma_all if test_pred[i] != "melanoma"),
        }
        malignant_all = [i for i, t in enumerate(test_truth) if t in MALIGNANT]
        row["malignant_missed_and_answered"] = sum(
            1 for i in malignant_all if answered[i] and test_pred[i] not in MALIGNANT
        )
        row["malignant_missed_at_full_coverage"] = sum(
            1 for i in malignant_all if test_pred[i] not in MALIGNANT
        )
        summary["coverage"].append(row)

        print(f"     {target:.0%}     |      {threshold:.4f}      |       {row['test_coverage']:.1%}"
              f"        |  {row['accuracy']:.4f}  |  {row['balanced_accuracy']:.4f}")

    target90 = next(r for r in summary["coverage"] if r["coverage_target"] == 0.90)
    print("\nprzy celu pokrycia 90%:")
    print(f"  odesłane do lekarza: {len(test_rows) - target90['n_answered']} zdjęć")
    for label, count in sorted(target90["deferred_by_class"].items(), key=lambda kv: -kv[1]):
        total = sum(1 for t in test_truth if t == label)
        print(f"    {label:<22} {count:3d} z {total:3d}")
    mel = target90["melanoma"]
    print(f"  czerniaki: {mel['n_deferred']} odesłanych, {mel['missed_and_answered']} przeoczonych "
          f"mimo odpowiedzi (przy pełnym pokryciu {mel['missed_at_full_coverage']})")
    print(f"  nowotwory złośliwe uznane za łagodne: {target90['malignant_missed_and_answered']} "
          f"(przy pełnym pokryciu {target90['malignant_missed_at_full_coverage']})")

    destination = out_dir / "selective_mode_summary.json"
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nzapisano {destination}")


if __name__ == "__main__":
    main()
