"""Run 8: dłuższy trening, prawdziwe 640 px, rozkład losowania i czyszczenie etykiet.

Dlaczego ten run powstał
-----------------------
Przegląd literatury i rachunek na wynikach runu 6 (szczegóły w `RESEARCH.md`, sekcje 13-15)
pokazały trzy niedoróbki przepisu, a nie architektury:

1. **Model jest niedotrenowany.** Zbiór treningowy ma 51 947 zdjęć, a `samples_per_epoch`
   wynosi 14 000. Przy najlepszej epoce (16 dla cn42) model zobaczył 238 000 próbek, czyli
   4,6 przejścia przez zbiór. Przy losowaniu w pełni zbalansowanym znamiona dostają 2000
   losowań na epokę na 24 502 zdjęcia, więc około 25% zdjęć znamion nie jest pokazywanych
   ani razu. Zwycięzca SIIM-ISIC 2020 trenował każdy model na ~500 tys. próbek.
   **Skutek uboczny: wniosek runu 4 („więcej danych nie pomaga") jest przedwczesny** -
   budżet próbek się nie zmienił, więc dołożone 27 790 zdjęć nie zwiększyło obliczeń.
2. **`class_balance_power` = 1.0 było zaszyte na stałe** i nigdy nie ruszone przez sześć runów.
   Literatura (Kang i in., *Decoupling Representation and Classifier*, arXiv:1910.09217)
   wskazuje pełne zbalansowanie jako najgorszą strategię dla ogólnego accuracy i jako
   przeuczającą na klasach rzadkich. Widać to w naszych liczbach: balanced accuracy (0,7765)
   jest wyższe niż accuracy (0,7689).
3. **Zapis zbioru w 448 px pomniejsza HAM10000**, które ma natywnie 600x450. FixRes w runie 6
   nie miał szans, bo detal został wyrzucony na etapie budowania zbioru, a nie dlatego, że go nie ma.

Do tego czwarta dźwignia z literatury o jakości danych (Cassidy i in. 2022, audyt Nature 2025):
**czyszczenie etykiet** w zbiorze treningowym.

Co robi ten skrypt
------------------
Faza 0. Buduje zbiór w 640 px w **osobnym katalogu**, żeby nie podmienić danych runu 6.
        Podział val/test jest ten sam co w runach 1-7 (ziarno 42, limit 300 na klasę, asercja).
Faza 1. Czyszczenie etykiet: `--clean-folds` szybkich modeli w 384 px, każdy uczony na
        pozostałych foldach **rozłącznych po zmianie**, daje predykcje out-of-fold dla całego
        treningu. Odrzucane są zdjęcia, którym model pewnie przypisuje inną klasę, z limitem
        na klasę, żeby nie wyciąć klasy rzadkiej. **Czyszczony jest wyłącznie trening.**
Faza 2. Trening ConvNeXt-Small w 448 px: `--samples-per-epoch` 28 000, `--epochs` 45,
        `--class-balance-power` 0,7, reszta przepisu jak w runie 6 (EMA, layer decay, cosine).
Faza 3. cRT (classifier re-training): zamrożony backbone, cechy policzone raz, a potem sama
        warstwa liniowa uczona pod kilka wykładników losowania. Wybór na **czystej walidacji**
        z regułą akceptacji: accuracy musi wzrosnąć, a balanced accuracy i czułość czerniaka
        nie mogą spaść więcej niż o zadany próg. Gdy nic nie przejdzie, zostaje oryginalna głowica.
Faza 4. Ewaluacja: te same podzbiory i te same testy co w runie 6, plus trzy rzeczy, których
        run 6 nie miał:
          - **krzywa pokrycie-trafność** (próg pewności z czystej walidacji, zastosowany na teście),
          - **rozbicie wyników na zbiory źródłowe** (HAM10000 / ISIC 2019 / PAD-UFES-20),
          - pełne wektory siedmiu prawdopodobieństw **dla każdego wariantu** w plikach CSV.

Para wdrożeniowa pozostaje dwumodelowa: nowy ConvNeXt-Small + EfficientNet-B3 z runu 5/6
(B3 nie jest trenowany od nowa, chyba że `--retrain-b3`).

Uwaga o konstrukcji pliku
-------------------------
W odróżnieniu od runów 1-7 ten skrypt **nie powiela kodu budowania zbioru, kontroli wycieku i
ewaluacji**, tylko importuje `train_run6_seeds_fixres_colab.py` jako moduł i wywołuje jego
funkcje. Powód: ta część ma być identyczna co do bitu, żeby porównanie z runem 6 było sparowane,
a przepisanie 1500 linii to wyłącznie okazja do pomyłki. Nowy jest tylko kod tego, co się różni.
Oba pliki muszą leżeć obok siebie (albo wskaż `--run6-script`).

Użycie w Colabie
----------------
    !python train_run8_longer_highres_colab.py

Czas na A100: zbiór 640 px ~8 min, czyszczenie ~35 min, trening ~2,5-3 h, cRT ~10 min,
ewaluacja ~25 min. Razem około **4 godzin**. Szybki wariant do sprawdzenia potoku:
`--clean-folds 0 --epochs 3 --samples-per-epoch 4000 --bootstrap 100`.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

RUN = "run8"
DRIVE_ROOT = "/content/drive/MyDrive/dermavision_lesion_grouped"

# Jedna trenowana sieć; B3 dołącza jako drugi głos bez trenowania.
MODEL_SPEC = {"key": "cn8", "backbone": "convnext_small", "seed": 42}
B3_SPEC = {"key": "b3", "backbone": "efficientnet_b3", "seed": 42,
           "import_from_run5": "best_efficientnet_b3_run5.pt"}

# Warianty porównywane na teście: nowy model, nowa para, oraz punkty odniesienia z runu 6 i 4.
REFERENCE_CHECKPOINTS = (
    ("run6_cn42", "best_cn42_run6.pt", "run6"),
    ("run6_b3", "best_b3_run6.pt", "run6"),
)

SOURCE_LABELS = {
    "ham10000": "HAM10000",
    "isic2019": "ISIC 2019 (BCN20000 + MSK)",
    "pad_ufes20": "PAD-UFES-20 (telefon)",
    "isic_archive": "ISIC Archive",
}

COVERAGE_TARGETS = (1.0, 0.95, 0.90, 0.85, 0.80)


# --------------------------------------------------------------------------
# Argumenty. Nazwy pól muszą pokrywać te, których używają funkcje runu 6.
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 8: longer schedule, a real 640 px dataset, sampling power and label cleaning.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Ścieżki
    parser.add_argument("--workdir", default="/content/dermavision_lesion_grouped")
    parser.add_argument("--data-dir", default=None, help="Domyślnie <workdir>/lesion_grouped_v4_cls_640")
    parser.add_argument("--raw-dir", default=None, help="Domyślnie <workdir>/raw (wspólny z runami 1-7)")
    parser.add_argument("--drive-root", default=DRIVE_ROOT)
    parser.add_argument("--export-dir", default=None, help="Domyślnie <drive-root>/export_v8")
    parser.add_argument("--run6-dir", default=None, help="Domyślnie <drive-root>/export_v6")
    parser.add_argument("--run5-dir", default=None, help="Domyślnie <drive-root>/export_v5")
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--archive-tar", default=None, help="Domyślnie <drive-root>/isic_archive_448.tar")
    parser.add_argument("--run6-script", default=None,
                        help="Domyślnie train_run6_seeds_fixres_colab.py obok tego pliku.")
    parser.add_argument("--download-threads", type=int, default=32)
    parser.add_argument("--no-drive", action="store_true")
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")

    # Dźwignia 1: dłuższy trening
    parser.add_argument("--samples-per-epoch", type=int, default=28000,
                        help="Run 6 miał 14000, co dawało 4,6 przejścia przez zbiór.")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=12)

    # Dźwignia 2: rozdzielczość
    parser.add_argument("--resize-to", type=int, default=640,
                        help="Dłuższy bok zapisywanych zdjęć. Run 6 miał 448, a HAM10000 ma natywnie 600x450.")
    parser.add_argument("--imgsz", type=int, default=448)

    # Dźwignia 3: rozkład losowania
    parser.add_argument("--class-balance-power", type=float, default=0.7,
                        help="1.0 = pełne zbalansowanie klas (run 6), 0.5 = pierwiastkowe, 0.0 = naturalne.")
    parser.add_argument("--crt-powers", default="0.0,0.3,0.5,0.7,1.0",
                        help="Wykładniki losowania sprawdzane przy ponownym uczeniu samej głowicy.")
    parser.add_argument("--crt-steps", type=int, default=4000)
    parser.add_argument("--crt-batch", type=int, default=512)
    parser.add_argument("--crt-lr", type=float, default=1e-3)
    parser.add_argument("--skip-crt", action="store_true")
    parser.add_argument("--max-bal-drop", type=float, default=0.015,
                        help="Ile balanced accuracy na czystym val wolno oddać za wzrost accuracy.")
    parser.add_argument("--max-melanoma-drop", type=float, default=0.01,
                        help="Ile czułości czerniaka na czystym val wolno oddać. Twardy warunek kliniczny.")
    parser.add_argument("--min-val-gain", type=float, default=0.002)

    # Dźwignia 4: czyszczenie etykiet
    parser.add_argument("--clean-folds", type=int, default=2, help="0 wyłącza czyszczenie.")
    parser.add_argument("--clean-epochs", type=int, default=12)
    parser.add_argument("--clean-imgsz", type=int, default=384)
    parser.add_argument("--clean-samples-per-epoch", type=int, default=14000)
    parser.add_argument("--clean-drop-frac", type=float, default=0.03,
                        help="Ułamek zbioru treningowego odrzucany jako prawdopodobnie źle oznaczony.")
    parser.add_argument("--clean-max-frac-per-class", type=float, default=0.10)
    parser.add_argument("--clean-min-per-class", type=int, default=200)

    # Trening ogólnie
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--layer-decay", type=float, default=0.92)
    parser.add_argument("--retrain-b3", action="store_true", help="Trenuj B3 tutaj zamiast brać go z runu 5.")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--swa-start-fraction", type=float, default=0.6)
    parser.add_argument("--bn-recalibration-batches", type=int, default=100)

    # Ewaluacja (nazwy zgodne z runem 6)
    parser.add_argument("--dup-false-match-rate", type=float, default=0.002)
    parser.add_argument("--dup-calibration-sample", type=int, default=3000)
    parser.add_argument("--dup-min-sensitivity", type=float, default=0.9)
    parser.add_argument("--target-sensitivities", default="0.90,0.95,0.98")
    parser.add_argument("--prevalences", default="0.01,0.05")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.65)
    parser.add_argument("--margin-threshold", type=float, default=0.1)
    parser.add_argument("--min-tpr", type=float, default=0.8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    args, unknown = parser.parse_known_args()
    unexpected = [a for a in unknown if a.startswith("--")]
    if unexpected:
        parser.error(f"nieznane argumenty: {' '.join(unexpected)}")
    # Pola, których oczekują funkcje runu 6, a które u nas mają inne nazwy albo stałe wartości.
    args.manifest_url_base = "https://raw.githubusercontent.com/Kvmyk/DermaFoto/main/backend/colab/data"
    args.epochs_convnext = args.epochs
    args.epochs_b3 = args.epochs
    args.convnext_layer_decay = args.layer_decay
    args.fixres_imgsz = 0
    return args


def locate_run6_script(args) -> Path:
    """`__file__` nie istnieje przy wklejeniu pliku do komórki Colaba, stąd obejście."""
    if args.run6_script:
        return Path(args.run6_script)
    name = "train_run6_seeds_fixres_colab.py"
    here = Path(globals()["__file__"]).parent if "__file__" in globals() else Path.cwd()
    for candidate in (here / name, Path.cwd() / name, Path("/content") / name):
        if candidate.exists():
            return candidate
    return here / name


def load_run6(args):
    import importlib.util
    import sys

    path = locate_run6_script(args)
    if not path.exists():
        raise RuntimeError(f"nie znalazłem {path}; wskaż go przez --run6-script")
    spec = importlib.util.spec_from_file_location("train_run6_seeds_fixres_colab", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # main() się nie uruchomi, bo __name__ != "__main__"
    print(f"Kod wspólny z runem 6: {path}")
    return module


def checkpoint_path(export_dir: Path, key: str, variant: str = "best") -> Path:
    suffix = "" if variant == "best" else f"_{variant}"
    return export_dir / f"best_{key}_{RUN}{suffix}.pt"


# --------------------------------------------------------------------------
# Faza 1: czyszczenie etykiet przez predykcje out-of-fold
# --------------------------------------------------------------------------


def lesion_folds(run6, train_items: list[tuple[str, int]], lookup: dict, folds: int) -> list[int]:
    """Przydział każdego zdjęcia treningowego do foldu, rozłącznie po zmianie skórnej."""
    import hashlib

    assignment = []
    for item_id, _ in train_items:
        group = run6.group_of(run6.stem_of(item_id), lookup)
        digest = hashlib.sha1(group.encode("utf-8")).hexdigest()
        assignment.append(int(digest, 16) % folds)
    return assignment


def train_fold_model(run6, args, data_dir: Path, items, excluded, lookup, keep_mask, device, label: str):
    """Mały model na części zbioru, wyłącznie po to, żeby ocenić resztę. Nie jest zapisywany."""
    import timm
    import torch
    from timm.optim import create_optimizer_v2

    recipe = {
        **run6.SHARED_RECIPE,
        **run6.RECIPES["convnext_small"],
        "imgsz": args.clean_imgsz,
        "batch": args.batch,
        "samples_per_epoch": args.clean_samples_per_epoch,
        "epochs": args.clean_epochs,
        "warmup_epochs": 2,
        "patience": args.clean_epochs,  # bez wczesnego zatrzymania: chodzi o predykcje, nie o wynik
        "layer_decay": args.layer_decay,
        "pretrained_tag": run6.PRETRAINED_TAG["convnext_small"],
        "seed": args.seed,
        "class_balance_power": 1.0,
    }
    run6.set_seed(args.seed)
    loaders = build_train_loaders(run6, args, data_dir, items, excluded, lookup, recipe, keep_mask)
    model = timm.create_model(recipe["pretrained_tag"], pretrained=True, num_classes=len(run6.CLASSES),
                              drop_rate=recipe["dropout"], drop_path_rate=recipe["drop_path"]).to(device)
    if device.startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    ema = run6.WeightEma(model, recipe["ema_decay"])
    optimizer = create_optimizer_v2(model, opt="adamw", lr=recipe["lr"],
                                    weight_decay=recipe["weight_decay"], layer_decay=recipe["layer_decay"])
    for group in optimizer.param_groups:
        group["lr"] = recipe["lr"] * group.get("lr_scale", 1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    scaler = run6.make_grad_scaler(device)
    criterion = torch.nn.CrossEntropyLoss()
    tmp = Path(args.export_dir_resolved) / f"_clean_{label}"
    run6.fit(model, ema, optimizer, scheduler, scaler, criterion, loaders, recipe, args, device,
             tmp.with_suffix(".state.pt"), tmp.with_suffix(".partial.pt"), label, None)
    tmp.with_suffix(".state.pt").unlink(missing_ok=True)
    tmp.with_suffix(".partial.pt").unlink(missing_ok=True)
    return ema.module


def build_train_loaders(run6, args, data_dir: Path, items, excluded, lookup, recipe, keep_mask):
    """Jak `build_loaders` runu 6, ale odrzucone zdjęcia dostają wagę losowania 0."""
    import numpy as np
    import torch
    from torchvision import datasets

    train_set = datasets.ImageFolder(data_dir / "train", transform=run6.train_transform(recipe["imgsz"]))
    val_set = datasets.ImageFolder(data_dir / "val", transform=run6.eval_transform(recipe["imgsz"]))
    if train_set.classes != run6.CLASSES or val_set.classes != run6.CLASSES:
        raise RuntimeError(f"nieoczekiwane katalogi klas: {train_set.classes}")
    weights = run6.lesion_balanced_weights(items["train"], lookup, recipe["class_balance_power"])
    weights = [w * float(k) for w, k in zip(weights, keep_mask)]
    if sum(weights) <= 0:
        raise RuntimeError("wszystkie wagi losowania są zerowe")
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=recipe["samples_per_epoch"],
                                                     replacement=True)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=recipe["batch"], sampler=sampler, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_keep = [p for p, (i, _) in enumerate(items["val"]) if i not in excluded["val"]]
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(val_set, val_keep), batch_size=64, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    val_labels = np.array([items["val"][p][1] for p in val_keep])
    return train_loader, val_loader, val_labels


def predict_subset(run6, model, data_dir: Path, imgsz: int, indices, args, device):
    """Prawdopodobieństwa modelu dla wskazanych pozycji zbioru treningowego."""
    import numpy as np
    import torch
    from torchvision import datasets

    dataset = datasets.ImageFolder(data_dir / "train", transform=run6.eval_transform(imgsz))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, list(indices)), batch_size=64, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    model = model.to(device)
    if device.startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    logits, labels = run6.predict_logits(model, loader, device)
    return np.asarray(run6.softmax(logits)), labels


def clean_training_labels(run6, args, data_dir: Path, items, excluded, lookup, device) -> dict:
    """Predykcje out-of-fold -> lista zdjęć treningowych odrzuconych jako prawdopodobnie źle oznaczone."""
    import numpy as np

    train_items = items["train"]
    n = len(train_items)
    folds = lesion_folds(run6, train_items, lookup, args.clean_folds)
    labels = np.array([c for _, c in train_items])
    p_true = np.full(n, np.nan)
    p_best_other = np.full(n, np.nan)

    for fold in range(args.clean_folds):
        held_out = np.array([i for i in range(n) if folds[i] == fold])
        keep_mask = [0 if f == fold else 1 for f in folds]
        print(f"\n=== Czyszczenie etykiet: fold {fold + 1}/{args.clean_folds}, "
              f"trening na {sum(keep_mask)} zdjęciach, ocena {len(held_out)} ===")
        model = train_fold_model(run6, args, data_dir, items, excluded, lookup, keep_mask, device,
                                 f"clean{fold}")
        probs, _ = predict_subset(run6, model, data_dir, args.clean_imgsz, held_out, args, device)
        rows = np.arange(len(held_out))
        p_true[held_out] = probs[rows, labels[held_out]]
        masked = probs.copy()
        masked[rows, labels[held_out]] = -1.0
        p_best_other[held_out] = masked.max(axis=1)
        del model
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    scored = ~np.isnan(p_true)
    margin = np.where(scored, p_best_other - p_true, -np.inf)  # duże = model pewnie mówi co innego
    budget = int(round(args.clean_drop_frac * n))
    order = np.argsort(-margin)

    per_class_total = {c: int((labels == c).sum()) for c in range(len(run6.CLASSES))}
    per_class_dropped = {c: 0 for c in per_class_total}
    drop: list[int] = []
    for index in order:
        if len(drop) >= budget or margin[index] <= 0:
            break
        c = int(labels[index])
        room_frac = int(args.clean_max_frac_per_class * per_class_total[c])
        room_min = per_class_total[c] - per_class_dropped[c] - args.clean_min_per_class
        if per_class_dropped[c] >= room_frac or room_min <= 0:
            continue
        drop.append(int(index))
        per_class_dropped[c] += 1

    keep_mask = [1] * n
    for index in drop:
        keep_mask[index] = 0
    report = {
        "folds": args.clean_folds,
        "train_images": n,
        "dropped": len(drop),
        "dropped_fraction": len(drop) / n,
        "dropped_per_class": {run6.CLASSES[c]: per_class_dropped[c] for c in per_class_dropped},
        "kept_per_class": {run6.CLASSES[c]: per_class_total[c] - per_class_dropped[c] for c in per_class_total},
        "examples": [
            {"id": train_items[i][0], "label": run6.CLASSES[int(labels[i])],
             "p_true": round(float(p_true[i]), 4), "p_best_other": round(float(p_best_other[i]), 4)}
            for i in drop[:25]
        ],
    }
    print(f"\nCzyszczenie etykiet: odrzucono {len(drop)} z {n} zdjęć treningowych "
          f"({100 * len(drop) / n:.1f}%)")
    for name, count in sorted(report["dropped_per_class"].items(), key=lambda kv: -kv[1]):
        if count:
            print(f"  {name:<22} {count:4d} z {per_class_total[run6.CLASSES.index(name)]}")
    return {"keep_mask": keep_mask, "report": report,
            "dropped_ids": [train_items[i][0] for i in drop]}


# --------------------------------------------------------------------------
# Faza 2: trening głównego modelu
# --------------------------------------------------------------------------


def recipe_for(run6, args, spec: dict) -> dict:
    backbone = spec["backbone"]
    recipe = {
        **run6.SHARED_RECIPE,
        **run6.RECIPES[backbone],
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr": args.lr,
        "samples_per_epoch": args.samples_per_epoch,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "patience": args.patience,
        "class_balance_power": args.class_balance_power,
        "pretrained_tag": run6.PRETRAINED_TAG.get(backbone, backbone),
        "seed": spec["seed"],
    }
    recipe["layer_decay"] = args.layer_decay if backbone == "convnext_small" else None
    return recipe


def train_main_model(run6, args, spec: dict, data_dir: Path, export_dir: Path, items, excluded, lookup,
                     keep_mask, device) -> dict:
    import timm
    import torch
    from timm.optim import create_optimizer_v2

    recipe = recipe_for(run6, args, spec)
    key = spec["key"]
    best_path = checkpoint_path(export_dir, key, "best")
    if best_path.exists() and not args.retrain:
        print(f"Checkpoint istnieje, pomijam trening: {best_path.name}")
        return {"recipe": recipe, "reused": True}

    state_path = export_dir / f"best_{key}_{RUN}_train_state.pt"
    partial_path = export_dir / f"best_{key}_{RUN}_partial.pt"
    print(f"\n=== Trening {key} ({spec['backbone']}, ziarno {spec['seed']}) ===")
    print(f"    {recipe['epochs']} epok po {recipe['samples_per_epoch']} próbek w {recipe['imgsz']} px, "
          f"wykładnik losowania {recipe['class_balance_power']}")
    kept = sum(keep_mask)
    print(f"    zbiór treningowy: {kept} zdjęć; przejść przez zbiór przy pełnym planie: "
          f"{recipe['epochs'] * recipe['samples_per_epoch'] / max(kept, 1):.1f}")

    run6.set_seed(spec["seed"])
    loaders = build_train_loaders(run6, args, data_dir, items, excluded, lookup, recipe, keep_mask)
    model = timm.create_model(recipe["pretrained_tag"], pretrained=True, num_classes=len(run6.CLASSES),
                              drop_rate=recipe["dropout"], drop_path_rate=recipe["drop_path"]).to(device)
    if device.startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    ema = run6.WeightEma(model, recipe["ema_decay"])
    optimizer_kwargs = {"opt": "adamw", "lr": recipe["lr"], "weight_decay": recipe["weight_decay"]}
    if recipe["layer_decay"]:
        optimizer_kwargs["layer_decay"] = recipe["layer_decay"]
    optimizer = create_optimizer_v2(model, **optimizer_kwargs)
    for group in optimizer.param_groups:
        group["lr"] = recipe["lr"] * group.get("lr_scale", 1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    scaler = run6.make_grad_scaler(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=recipe["label_smoothing"])
    # SWA odpada: w runie 6 wygrała raz na trzy modele, a porównanie było z definicji stronnicze
    # wobec niej, bo „najlepsza epoka" była wybierana pod tę samą walidację.
    result = run6.fit(model, ema, optimizer, scheduler, scaler, criterion, loaders, recipe, args, device,
                      state_path, partial_path, key, None)
    best_weights = torch.load(partial_path, map_location="cpu", weights_only=False)["model_state_dict"]
    run6.save_checkpoint(best_path, best_weights, spec, recipe, recipe["imgsz"], "best",
                         {"checkpoint_epoch": result["best"]["epoch"],
                          "best_val_balanced_acc": result["best"]["score"],
                          "history": result["history"], "run": RUN})
    run6.save_checkpoint(checkpoint_path(export_dir, key, "last"), result["last_state"], spec, recipe,
                         recipe["imgsz"], "last",
                         {"checkpoint_epoch": result["history"][-1]["epoch"], "history": result["history"],
                          "run": RUN})
    partial_path.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
    del model, ema
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {"recipe": recipe, "best": result["best"], "history": result["history"], "reused": False}


# --------------------------------------------------------------------------
# Faza 3: cRT, czyli ponowne uczenie samej głowicy pod różne rozkłady losowania
# --------------------------------------------------------------------------


def extract_features(run6, args, model_path: Path, data_dir: Path, split: str, indices, device):
    """Wektory cech sprzed warstwy klasyfikującej, transformacja ewaluacyjna (bez augmentacji)."""
    import numpy as np
    import torch
    from torchvision import datasets

    model, checkpoint = run6.load_checkpoint_model(model_path)
    imgsz = checkpoint.get("imgsz", args.imgsz)
    dataset = datasets.ImageFolder(data_dir / split, transform=run6.eval_transform(imgsz))
    subset = dataset if indices is None else torch.utils.data.Subset(dataset, list(indices))
    loader = torch.utils.data.DataLoader(subset, batch_size=64, shuffle=False,
                                         num_workers=args.workers, pin_memory=True)
    model = model.to(device).eval()
    if device.startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    feats, labels = [], []
    cuda = device.startswith("cuda")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            if cuda:
                images = images.contiguous(memory_format=torch.channels_last)
            hidden = model.forward_features(images)
            pooled = model.forward_head(hidden, pre_logits=True)
            feats.append(pooled.float().cpu())
            labels.append(targets)
    classifier = model.get_classifier()
    base = (classifier.weight.detach().float().cpu().clone(), classifier.bias.detach().float().cpu().clone())
    del model
    if cuda:
        torch.cuda.empty_cache()
    return torch.cat(feats).numpy(), np.concatenate([t.numpy() for t in labels]), base


def train_linear_head(run6, args, features, labels, weights, base, device):
    """Warstwa liniowa na zamrożonych cechach, losowanie według podanych wag."""
    import numpy as np
    import torch

    x = torch.from_numpy(features).float()
    y = torch.from_numpy(labels).long()
    head = torch.nn.Linear(x.shape[1], len(run6.CLASSES))
    with torch.no_grad():
        head.weight.copy_(base[0])
        head.bias.copy_(base[1])
    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.crt_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.crt_steps)
    criterion = torch.nn.CrossEntropyLoss()
    probabilities = np.asarray(weights, dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    rng = np.random.default_rng(args.seed)
    x_device, y_device = x.to(device), y.to(device)
    head.train()
    for _ in range(args.crt_steps):
        batch = rng.choice(len(y), size=min(args.crt_batch, len(y)), replace=True, p=probabilities)
        index = torch.from_numpy(batch).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(head(x_device[index]), y_device[index])
        loss.backward()
        optimizer.step()
        scheduler.step()
    head.eval()
    return head.weight.detach().float().cpu(), head.bias.detach().float().cpu()


def head_scores(run6, features_val, labels_val, weight, bias):
    import numpy as np

    logits = features_val @ weight.numpy().T + bias.numpy()
    probs = np.asarray(run6.softmax(logits))
    preds = probs.argmax(axis=1)
    mel = run6.CLASSES.index("melanoma")
    mask = labels_val == mel
    return {
        "accuracy": float((preds == labels_val).mean()),
        "balanced_accuracy": run6.balanced_accuracy_np(preds, labels_val),
        "melanoma_recall": float((preds[mask] == mel).mean()) if mask.any() else float("nan"),
    }


def classifier_prefix(run6, model_path: Path) -> str:
    """Nazwa modułu warstwy klasyfikującej w `state_dict`, wzięta wprost z modelu."""
    model, _ = run6.load_checkpoint_model(model_path)
    classifier = model.get_classifier()
    for name, module in model.named_modules():
        if module is classifier:
            del model
            return name
    raise RuntimeError("nie znalazłem warstwy klasyfikującej w modelu")


def run_crt(run6, args, model_path: Path, data_dir: Path, items, excluded, lookup, keep_mask, device) -> dict:
    """Sweep wykładnika losowania dla samej głowicy, wybór na czystej walidacji."""
    import numpy as np
    import torch

    print("\n=== cRT: ponowne uczenie głowicy na zamrożonych cechach ===")
    kept_indices = [i for i, k in enumerate(keep_mask) if k]
    feats_train, y_train, base = extract_features(run6, args, model_path, data_dir, "train", kept_indices, device)
    val_keep = [p for p, (i, _) in enumerate(items["val"]) if i not in excluded["val"]]
    feats_val, y_val, _ = extract_features(run6, args, model_path, data_dir, "val", val_keep, device)
    print(f"    cechy: trening {feats_train.shape}, walidacja {feats_val.shape}")

    baseline = head_scores(run6, feats_val, y_val, *base)
    print(f"    głowica z treningu: accuracy {baseline['accuracy']:.4f}, "
          f"balanced {baseline['balanced_accuracy']:.4f}, czerniak {baseline['melanoma_recall']:.4f}")

    kept_items = [items["train"][i] for i in kept_indices]
    candidates = {"trained": {"scores": baseline, "head": base, "power": None}}
    for token in args.crt_powers.split(","):
        token = token.strip()
        if not token:
            continue
        power = float(token)
        weights = run6.lesion_balanced_weights(kept_items, lookup, power)
        head = train_linear_head(run6, args, feats_train, y_train, weights, base, device)
        scores = head_scores(run6, feats_val, y_val, *head)
        candidates[f"crt_p{power:g}"] = {"scores": scores, "head": head, "power": power}
        print(f"    wykładnik {power:<4g} accuracy {scores['accuracy']:.4f}, "
              f"balanced {scores['balanced_accuracy']:.4f}, czerniak {scores['melanoma_recall']:.4f}")

    accepted = "trained"
    for name, entry in candidates.items():
        if name == "trained":
            continue
        s = entry["scores"]
        if s["accuracy"] < baseline["accuracy"] + args.min_val_gain:
            continue
        if s["balanced_accuracy"] < baseline["balanced_accuracy"] - args.max_bal_drop:
            continue
        if s["melanoma_recall"] < baseline["melanoma_recall"] - args.max_melanoma_drop:
            continue
        if s["accuracy"] > candidates[accepted]["scores"]["accuracy"]:
            accepted = name
    print(f"    przyjęto: {accepted}"
          + ("" if accepted == "trained" else f" (wykładnik {candidates[accepted]['power']:g})"))

    if accepted != "trained":
        prefix = classifier_prefix(run6, model_path)
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"]
        weight, bias = candidates[accepted]["head"]
        weight_key, bias_key = f"{prefix}.weight", f"{prefix}.bias"
        if state[weight_key].shape != weight.shape or state[bias_key].shape != bias.shape:
            raise RuntimeError(f"kształt głowicy się nie zgadza: {state[weight_key].shape} vs {weight.shape}")
        state[weight_key] = weight
        state[bias_key] = bias
        payload["crt"] = {"accepted": accepted, "power": candidates[accepted]["power"],
                          "val": candidates[accepted]["scores"], "baseline_val": baseline}
        torch.save(payload, model_path)
        print(f"    zapisano nową głowicę do {model_path.name} ({weight_key}, {bias_key})")

    return {
        "baseline_val": baseline,
        "candidates": {k: v["scores"] | {"power": v["power"]} for k, v in candidates.items()},
        "accepted": accepted,
        "rule": {"min_val_gain": args.min_val_gain, "max_bal_drop": args.max_bal_drop,
                 "max_melanoma_drop": args.max_melanoma_drop},
    }


# --------------------------------------------------------------------------
# Faza 4: tryb selektywny i rozbicie na zbiory źródłowe
# --------------------------------------------------------------------------


def write_eval_dataset(run6, all_samples, membership, target: Path, resize_to: int, workers: int) -> Path:
    """Same val i test w zadanej rozdzielczości zapisu, do oceny modeli z wcześniejszych runów.

    Modele runu 6 były uczone na zbiorze zapisanym w 448 px. Ocenianie ich na zbiorze 640 px
    byłoby drobnym przesunięciem dystrybucji **na ich niekorzyść**, czyli w stronę wygodną dla
    runu 8. Kolejność zdjęć jest ta sama co w zbiorze 640 px (ImageFolder sortuje nazwy), więc
    porównania pozostają sparowane co do zdjęcia.
    """
    from multiprocessing.pool import ThreadPool

    from tqdm import tqdm

    probe = sorted((target / "test").glob("*/*.jpg"))
    expected = sum(1 for v in membership.values() if v in ("val", "test"))
    if len(sorted((target / "val").glob("*/*.jpg"))) + len(probe) == expected:
        print(f"Zbiór oceniający w {resize_to} px już jest w {target}.")
        return target
    by_key = {s.key: s for s in all_samples}
    jobs = []
    for key, split_name in membership.items():
        if split_name not in ("val", "test"):
            continue
        sample = by_key[key]
        destination = target / split_name / sample.class_name
        destination.mkdir(parents=True, exist_ok=True)
        jobs.append((str(sample.path), str(destination / f"{sample.path.stem}.jpg"), resize_to))
    with ThreadPool(max(1, workers * 2)) as pool:
        for _ in tqdm(pool.imap_unordered(run6._write_one, jobs, chunksize=16), total=len(jobs),
                      desc=f"Zbiór oceniający {resize_to} px"):
            pass
    return target


def selective_curve(run6, probs_val, labels_val, probs_test, labels_test, subset_mask, targets) -> list[dict]:
    """Próg pewności z czystej walidacji, zastosowany na teście bez zmian."""
    import numpy as np

    conf_val = probs_val.max(axis=1)
    conf_test = probs_test.max(axis=1)
    preds_test = probs_test.argmax(axis=1)
    hit = preds_test == labels_test
    mel = run6.CLASSES.index("melanoma")
    malignant = [run6.CLASSES.index(c) for c in run6.BINARY_TASKS["malignant"]]
    rows = []
    for target in targets:
        threshold = 0.0 if target >= 1.0 else float(np.quantile(conf_val, 1.0 - target))
        answered = (conf_test >= threshold) & subset_mask
        pool = subset_mask
        is_mel = labels_test == mel
        is_mal = np.isin(labels_test, malignant)
        rows.append({
            "coverage_target": target,
            "threshold_from_val": threshold,
            "test_coverage": float(answered.sum() / max(pool.sum(), 1)),
            "n_answered": int(answered.sum()),
            "accuracy": float(hit[answered].mean()) if answered.any() else float("nan"),
            "balanced_accuracy": run6.balanced_accuracy_np(preds_test[answered], labels_test[answered])
            if answered.any() else float("nan"),
            "melanoma_deferred": int((is_mel & pool & ~answered).sum()),
            "melanoma_missed_and_answered": int((is_mel & answered & ~hit).sum()),
            "malignant_missed_and_answered": int((is_mal & answered & ~np.isin(preds_test, malignant)).sum()),
        })
    return rows


def per_source_metrics(run6, probs, labels, sources, subset_mask) -> dict:
    """Wyniki w rozbiciu na zbiory źródłowe: inna dystrybucja to inna trudność."""
    import numpy as np

    preds = probs.argmax(axis=1)
    hit = preds == labels
    out = {}
    for source in sorted(set(sources[subset_mask])):
        mask = subset_mask & (sources == source)
        if mask.sum() < 20:
            continue
        out[source] = {
            "label": SOURCE_LABELS.get(source, source),
            "n": int(mask.sum()),
            "accuracy": float(hit[mask].mean()),
            "balanced_accuracy": run6.balanced_accuracy_np(preds[mask], labels[mask]),
            "classes_present": int(len(set(labels[mask].tolist()))),
        }
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> None:
    import numpy as np
    import pandas as pd
    import torch

    args = parse_args()
    run6 = load_run6(args)

    on_colab = run6.mount_drive_if_colab(args)
    workdir = Path(args.workdir)
    data_dir = Path(args.data_dir) if args.data_dir else workdir / "lesion_grouped_v4_cls_640"
    raw_dir = Path(args.raw_dir) if args.raw_dir else workdir / "raw"
    drive_root = Path(args.drive_root)
    export_dir = Path(args.export_dir) if args.export_dir else drive_root / "export_v8"
    run6_dir = Path(args.run6_dir) if args.run6_dir else drive_root / "export_v6"
    run5_dir = Path(args.run5_dir) if args.run5_dir else drive_root / "export_v5"
    archive_tar = Path(args.archive_tar) if args.archive_tar else drive_root / "isic_archive_448.tar"
    export_dir.mkdir(parents=True, exist_ok=True)
    args.export_dir_resolved = str(export_dir)
    if on_colab:
        run6.warn_if_not_on_drive(export_dir.resolve(), "--export-dir")
    if args.resize_to < int(args.imgsz * 1.14):
        print(f"UWAGA: --resize-to {args.resize_to} jest poniżej {int(args.imgsz * 1.14)}, "
              f"czyli zdjęcia będą skalowane w górę.")

    run6.ensure_python_packages(args.no_install)
    run6.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}; wątki danych: {args.workers}")

    # ---- Faza 0: dane w 640 px, podział identyczny jak w runach 1-7 ----
    run6.ensure_raw_datasets(raw_dir, args.skip_download)
    ham = run6.collect_ham10000(raw_dir / "ham10000")
    isic = run6.collect_isic2019(raw_dir / "isic2019")
    pad = run6.collect_pad_ufes20(raw_dir / "pad_ufes20")
    samples = run6.dedupe_samples(ham + isic + pad)
    lookup = run6.build_group_lookup(ham, isic, pad)
    patient_by_stem = {s.path.stem: f"pad_patient:{s.patient_id}" for s in pad if s.patient_id}
    print(f"HAM10000: {len(ham)}, ISIC 2019: {len(isic)}, PAD-UFES-20: {len(pad)}, po deduplikacji: {len(samples)}")

    split = run6.RUN1_SPLIT
    run1_membership, _ = run6.assign_splits(samples, lookup, split["seed"], split["max_val"],
                                            split["max_test"], split["train_cap"])
    membership, manifest = run6.assign_splits(samples, lookup, split["seed"], split["max_val"],
                                              split["max_test"], None)
    for name in ("val", "test"):
        if {k for k, v in run1_membership.items() if v == name} != {k for k, v in membership.items() if v == name}:
            raise RuntimeError(f"{name}: wybór różni się od runów 1-3")
    print("Walidacja i test identyczne jak w runach 1-7.")

    manifest_dir = run6.locate_manifest(args, workdir)
    new_manifest = pd.read_csv(manifest_dir / run6.MANIFEST_FILES[0])
    current_manifest = pd.read_csv(manifest_dir / run6.MANIFEST_FILES[1])
    archive_dir = raw_dir / "isic_archive_448"
    available = run6.ensure_archive_photos(new_manifest, archive_dir, archive_tar, args)
    added, archive_report = run6.add_archive_samples(samples, membership, lookup, new_manifest,
                                                     current_manifest, archive_dir, available)
    all_samples = samples + added
    source_by_stem = {s.path.stem: s.source for s in all_samples}
    print(f"ISIC Archive: dołożono {archive_report['added_per_class']}")

    signature = run6.membership_signature(membership, all_samples, args.resize_to)
    signature_file = data_dir / "split_signature.txt"
    if signature_file.exists() and signature_file.read_text(encoding="utf-8").strip() == signature:
        print(f"Zbiór w {data_dir} ma zgodną sygnaturę, używam go ponownie.")
    else:
        print(f"Buduję zbiór w {args.resize_to} px (HAM10000 zostaje w natywnych 600x450)...")
        run6.write_dataset(all_samples, membership, manifest, data_dir, signature, args)

    items = {s: run6.split_items(data_dir, s) for s in ("train", "val", "test")}
    written = {s: len(items[s]) for s in items}
    expected = {s: sum(1 for v in membership.values() if v == s) for s in ("train", "val", "test")}
    if written != expected:
        raise RuntimeError(f"Zapisany zbiór {written} nie zgadza się z podziałem {expected}; usuń {data_dir}.")

    excluded, leakage_report = run6.run_leakage_guard(items, data_dir, lookup, patient_by_stem, args, rng)
    leakage_report["isic_archive"] = archive_report
    (export_dir / "leakage_audit.json").write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")

    # ---- Faza 1: czyszczenie etykiet ----
    cleaning = {"folds": 0, "dropped": 0, "dropped_fraction": 0.0, "skipped": True}
    keep_mask = [1] * len(items["train"])
    cleaning_path = export_dir / "label_cleaning.json"
    if args.clean_folds >= 2:
        if cleaning_path.exists() and not args.retrain:
            saved = json.loads(cleaning_path.read_text(encoding="utf-8"))
            dropped = set(saved.get("dropped_ids", []))
            keep_mask = [0 if item_id in dropped else 1 for item_id, _ in items["train"]]
            cleaning = saved["report"]
            print(f"Czyszczenie etykiet wczytane z {cleaning_path.name}: odrzucone {cleaning['dropped']}")
        else:
            result = clean_training_labels(run6, args, data_dir, items, excluded, lookup, device)
            keep_mask = result["keep_mask"]
            cleaning = result["report"]
            cleaning_path.write_text(json.dumps({"report": cleaning, "dropped_ids": result["dropped_ids"]},
                                                indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        print("Czyszczenie etykiet pominięte (--clean-folds 0).")

    # ---- Faza 2: trening ----
    training = {MODEL_SPEC["key"]: train_main_model(run6, args, MODEL_SPEC, data_dir, export_dir, items,
                                                    excluded, lookup, keep_mask, device)}
    b3_path = checkpoint_path(export_dir, B3_SPEC["key"], "best")
    if args.retrain_b3:
        training[B3_SPEC["key"]] = train_main_model(run6, args, B3_SPEC, data_dir, export_dir, items,
                                                    excluded, lookup, keep_mask, device)
    elif not b3_path.exists():
        for source in (run6_dir / "best_b3_run6.pt", run5_dir / B3_SPEC["import_from_run5"]):
            if source.exists():
                shutil.copyfile(source, b3_path)
                print(f"B3 wzięty bez trenowania: {source} -> {b3_path.name}")
                break
        else:
            raise RuntimeError(f"nie znalazłem checkpointu B3 w {run6_dir} ani {run5_dir}; "
                               f"użyj --retrain-b3")

    # ---- Faza 3: cRT ----
    crt = {"skipped": True}
    if not args.skip_crt:
        crt = run_crt(run6, args, checkpoint_path(export_dir, MODEL_SPEC["key"], "best"), data_dir,
                      items, excluded, lookup, keep_mask, device)

    # ---- Faza 4: ewaluacja ----
    cache_dir = export_dir / "logits_cache"
    sources = {"cn8": checkpoint_path(export_dir, MODEL_SPEC["key"], "best"), "b3": b3_path}
    for name, filename, directory in REFERENCE_CHECKPOINTS:
        path = (run6_dir if directory == "run6" else run5_dir) / filename
        if path.exists():
            sources[name] = path
        else:
            print(f"Pomijam punkt odniesienia {name}: brak {path}")

    # Modele z runu 6 ocenione na zbiorze zapisanym w 448 px, czyli w tej samej rozdzielczości,
    # w której były uczone; modele runu 8 na zbiorze 640 px. Kolejność zdjęć jest identyczna.
    reference_dir = data_dir
    if any(name.startswith("run6_") for name in sources):
        reference_dir = write_eval_dataset(run6, all_samples, membership,
                                           workdir / "eval_448_run6", 448, args.workers)
    data_dir_for = {name: (reference_dir if name.startswith("run6_") else data_dir) for name in sources}

    per_model: dict[str, dict] = {}
    for name, path in sources.items():
        per_model[name] = {}
        for split_name in ("val", "test"):
            logits, labels = run6.cached_logits(name, path, data_dir_for[name], split_name, cache_dir,
                                                args, device)
            per_model[name][split_name] = np.asarray(run6.softmax(logits))
            per_model[name][f"{split_name}_labels"] = labels
            reference_labels = per_model[list(sources)[0]].get(f"{split_name}_labels")
            if reference_labels is not None and not np.array_equal(labels, reference_labels):
                raise RuntimeError(f"{name}/{split_name}: inna kolejność zdjęć niż w pozostałych modelach")

    def blend(members: tuple[str, ...], split_name: str):
        stack = np.stack([per_model[m][split_name] for m in members])
        return stack.mean(axis=0)

    variants: dict[str, dict] = {}
    variants["run8_cn8"] = {s: per_model["cn8"][s] for s in ("val", "test")}
    variants["run8_cn8+b3"] = {s: blend(("cn8", "b3"), s) for s in ("val", "test")}
    variants["run8_b3"] = {s: per_model["b3"][s] for s in ("val", "test")}
    if "run6_cn42" in per_model:
        variants["run6_cn42"] = {s: per_model["run6_cn42"][s] for s in ("val", "test")}
        if "run6_b3" in per_model:
            variants["run6_cn42+b3"] = {s: blend(("run6_cn42", "run6_b3"), s) for s in ("val", "test")}

    ids = {s: [i for i, _ in items[s]] for s in ("val", "test")}
    y_val = per_model["cn8"]["val_labels"]
    y_test = per_model["cn8"]["test_labels"]
    val_clean = np.array([i not in excluded["val"] for i in ids["val"]])
    test_clean = np.array([i not in excluded["test"] for i in ids["test"]])
    # Identycznie jak w runie 6: zmiana jest rozpoznawalna, gdy archiwum zna jej `lesion_id`
    # albo gdy to zdjęcie ze smartfona z PAD-UFES-20. Od tego zależy podzbiór podstawowy (n=1220).
    archive_lesion_known = set(current_manifest.loc[current_manifest["lesion_id"].notna(), "isic_id"])
    identity_known = np.array([run6.stem_of(i) in archive_lesion_known
                               or run6.stem_of(i).startswith(run6.SMARTPHONE_PREFIX)
                               for i in ids["test"]])
    test_primary = test_clean & identity_known
    test_sources = np.array([source_by_stem.get(run6.stem_of(i), "unknown") for i in ids["test"]])
    smartphone = np.array([run6.stem_of(i).startswith(run6.SMARTPHONE_PREFIX) for i in ids["test"]])
    print(f"\nZdjęcia testowe: {len(ids['test'])} razem, {int(test_clean.sum())} czystych, "
          f"{int(test_primary.sum())} w podzbiorze podstawowym")

    thresholds = run6.sensitivity_thresholds(variants["run8_cn8+b3"]["val"][val_clean], y_val[val_clean], args)
    subsets = {
        "primary_test": test_primary,
        "clean_test": test_clean,
        "full_test": np.ones(len(ids["test"]), dtype=bool),
    }
    results: dict[str, dict] = {}
    for subset_name, mask in subsets.items():
        results[subset_name] = {}
        for name, probs in variants.items():
            results[subset_name][name] = run6.evaluate(probs["test"][mask], y_test[mask], thresholds, args, rng)

    # Walidacja też, żeby luka walidacja-test była widoczna bez liczenia offline.
    results["clean_val"] = {name: run6.evaluate(probs["val"][val_clean], y_val[val_clean], thresholds, args,
                                                rng, detailed=True)
                            for name, probs in variants.items()}

    # Tryb selektywny dla pary wdrożeniowej i dla samego modelu.
    selective = {
        name: selective_curve(run6, variants[name]["val"][val_clean], y_val[val_clean],
                              variants[name]["test"], y_test, test_primary, COVERAGE_TARGETS)
        for name in ("run8_cn8+b3", "run8_cn8")
    }

    # Rozbicie na zbiory źródłowe.
    by_source = {name: per_source_metrics(run6, variants[name]["test"], y_test, test_sources, test_primary)
                 for name in variants}

    # Porównania sparowane z runem 6.
    comparisons = {}
    if "run6_cn42+b3" in variants:
        comparisons["pair_run8_vs_run6"] = {
            "a": "run8_cn8+b3", "b": "run6_cn42+b3", "n": int(test_primary.sum()),
            "difference": run6.paired_bootstrap(variants["run8_cn8+b3"]["test"][test_primary],
                                                variants["run6_cn42+b3"]["test"][test_primary],
                                                y_test[test_primary], args, rng),
            "mcnemar": run6.mcnemar_report(variants["run8_cn8+b3"]["test"][test_primary],
                                           variants["run6_cn42+b3"]["test"][test_primary], y_test[test_primary]),
        }
    if "run6_cn42" in variants:
        comparisons["single_run8_vs_run6"] = {
            "a": "run8_cn8", "b": "run6_cn42", "n": int(test_primary.sum()),
            "difference": run6.paired_bootstrap(variants["run8_cn8"]["test"][test_primary],
                                                variants["run6_cn42"]["test"][test_primary],
                                                y_test[test_primary], args, rng),
            "mcnemar": run6.mcnemar_report(variants["run8_cn8"]["test"][test_primary],
                                           variants["run6_cn42"]["test"][test_primary], y_test[test_primary]),
        }
    comparisons["pair_vs_single_run8"] = {
        "a": "run8_cn8+b3", "b": "run8_cn8", "n": int(test_primary.sum()),
        "difference": run6.paired_bootstrap(variants["run8_cn8+b3"]["test"][test_primary],
                                            variants["run8_cn8"]["test"][test_primary],
                                            y_test[test_primary], args, rng),
        "complementarity": run6.complementarity(variants["run8_cn8"]["test"][test_primary],
                                                variants["run8_b3"]["test"][test_primary],
                                                variants["run8_cn8+b3"]["test"][test_primary],
                                                y_test[test_primary]),
    }

    # Koszt na CPU.
    latency = {name: run6.cpu_latency(path, args.cpu_threads) for name, path in
               (("cn8", sources["cn8"]), ("b3", sources["b3"]))}
    memory = run6.measure_memory([sources["cn8"], sources["b3"]], args.cpu_threads)
    pair_ms = latency["cn8"]["single_crop_ms"] + latency["b3"]["single_crop_ms"]

    # ---- Wydruk ----
    print("\n" + "=" * 78)
    print("WYNIKI RUNU 8 (test podstawowy, n=%d)" % int(test_primary.sum()))
    print("=" * 78)
    print(f"  {'wariant':22} {'accuracy':>9} {'balanced':>9} {'czerniak':>9} {'AUROC zł.':>10} {'ECE':>6}")
    for name in variants:
        r = results["primary_test"][name]
        print(f"  {name:22} {r['argmax']['accuracy']:>9.4f} {r['argmax']['balanced_accuracy']:>9.4f} "
              f"{r['argmax']['melanoma_recall']:>9.4f} {r['binary']['malignant']['auroc']:>10.4f} "
              f"{r['ece_top1']:>6.3f}")

    print("\nWalidacja czysta (do porównania z tym, co widać w trakcie treningu):")
    for name in variants:
        r = results["clean_val"][name]["argmax"]
        t = results["primary_test"][name]["argmax"]
        print(f"  {name:22} val {r['accuracy']:.4f}/{r['balanced_accuracy']:.4f}  "
              f"test {t['accuracy']:.4f}/{t['balanced_accuracy']:.4f}  "
              f"luka {100 * (t['accuracy'] - r['accuracy']):+.1f} pp")

    print("\nTryb selektywny, para run8_cn8+b3 (próg z czystej walidacji):")
    print(f"  {'cel':>6} {'próg':>8} {'pokrycie':>10} {'accuracy':>9} {'balanced':>9} "
          f"{'czerniak przeocz.':>18}")
    for row in selective["run8_cn8+b3"]:
        print(f"  {row['coverage_target']:>6.0%} {row['threshold_from_val']:>8.4f} "
              f"{row['test_coverage']:>10.1%} {row['accuracy']:>9.4f} {row['balanced_accuracy']:>9.4f} "
              f"{row['melanoma_missed_and_answered']:>18d}")

    print("\nRozbicie na zbiory źródłowe (para, test podstawowy):")
    for source, stats in sorted(by_source["run8_cn8+b3"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {stats['label']:<28} n={stats['n']:>4}  accuracy {stats['accuracy']:.4f}  "
              f"balanced {stats['balanced_accuracy']:.4f}  (klas: {stats['classes_present']})")

    for title, key in (("Para run 8 kontra para run 6", "pair_run8_vs_run6"),
                       ("Sam ConvNeXt run 8 kontra run 6", "single_run8_vs_run6"),
                       ("Para kontra sam model w runie 8", "pair_vs_single_run8")):
        if key in comparisons:
            run6.print_paired(title, comparisons[key]["difference"])

    print(f"\nKoszt na CPU ({args.cpu_threads} wątki): cn8 {latency['cn8']['single_crop_ms']:.0f} ms, "
          f"b3 {latency['b3']['single_crop_ms']:.0f} ms, para {pair_ms:.0f} ms")
    if memory:
        print(f"RSS świeżego procesu z obiema sieciami: {memory.get('loaded_mb', float('nan')):.0f} MB "
              f"(szczyt {memory.get('peak_mb', float('nan')):.0f} MB)")

    # ---- Pliki wyjściowe ----
    mal = [run6.CLASSES.index(c) for c in run6.BINARY_TASKS["malignant"]]
    mel = run6.CLASSES.index("melanoma")

    def write_predictions(path: Path, split_name: str, item_ids: list[str], labels, extra_columns: dict) -> None:
        names = list(variants)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            # Run 6 zapisywał pełne rozkłady tylko dla zwycięzcy; tu dla każdego wariantu,
            # żeby tryb selektywny i analizy pewności dały się policzyć bez ponownej inferencji.
            writer.writerow(["id", "true_class"] + list(extra_columns)
                            + [f"{n}:{col}" for n in names for col in ("pred", "p_malignant", "p_melanoma")]
                            + [f"{n}:p_{c}" for n in names for c in run6.CLASSES])
            for row, item_id in enumerate(item_ids):
                values = [item_id, run6.CLASSES[labels[row]]] + [column[row] for column in extra_columns.values()]
                for n in names:
                    p = variants[n][split_name][row]
                    values += [run6.CLASSES[int(p.argmax())], round(float(p[mal].sum()), 5), round(float(p[mel]), 5)]
                for n in names:
                    values += [round(float(v), 5) for v in variants[n][split_name][row]]
                writer.writerow(values)

    write_predictions(export_dir / "test_predictions.csv", "test", ids["test"], y_test, {
        "clean": test_clean.astype(int), "identity_known": identity_known.astype(int),
        "primary": test_primary.astype(int), "smartphone": smartphone.astype(int),
        "source": test_sources.tolist(),
        "exclusion_reason": [excluded["test"].get(i, "") for i in ids["test"]],
    })
    write_predictions(export_dir / "val_predictions.csv", "val", ids["val"], y_val, {
        "clean": val_clean.astype(int),
        "exclusion_reason": [excluded["val"].get(i, "") for i in ids["val"]],
    })

    summary = {
        "run": RUN,
        "levers": {
            "samples_per_epoch": args.samples_per_epoch,
            "epochs": args.epochs,
            "resize_to": args.resize_to,
            "imgsz": args.imgsz,
            "class_balance_power": args.class_balance_power,
            "label_cleaning": cleaning,
            "crt": crt,
        },
        "data_dir": str(data_dir),
        "split_manifest": manifest,
        "isic_archive": archive_report,
        "test_photos": {"split": len(ids["test"]), "clean": int(test_clean.sum()),
                        "primary": int(test_primary.sum())},
        "val_photos": {"split": len(ids["val"]), "clean": int(val_clean.sum())},
        "leakage_summary": leakage_report.get("leakage_summary", leakage_report),
        "training": training,
        "results": results,
        "selective_mode": selective,
        "by_source": by_source,
        "comparisons": comparisons,
        "cpu_latency": {**latency, "pair_ms": pair_ms, "memory": memory},
    }
    (export_dir / f"{RUN}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                              default=float), encoding="utf-8")

    best_pair = "run8_cn8+b3"
    config = {
        "backend_env": {
            "DERMAVISION_CLASSIFICATION_BACKEND": "ensemble",
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS":
                f"{sources['cn8'].name},{sources['b3'].name}",
            "DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS": "0.5,0.5",
            "DERMAVISION_CLASSIFICATION_THRESHOLD": round(
                next(r["threshold_from_val"] for r in selective[best_pair] if r["coverage_target"] == 0.90), 4),
        },
        "imgsz_per_model": {"cn8": args.imgsz, "b3": 384},
        "note": "Próg pewności odpowiada pokryciu 90% i jest wyznaczony na czystej walidacji.",
    }
    (export_dir / f"{RUN}_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    print(f"\nZapisano w {export_dir}:\n  {RUN}_summary.json, {RUN}_config.json, leakage_audit.json,\n"
          f"  label_cleaning.json, test_predictions.csv, val_predictions.csv, best_*_{RUN}*.pt")


if __name__ == "__main__":
    main()
