# DermaFoto classifier training on Google Colab

(The project was previously called DermaVision; Colab/Drive working directories such as
`dermavision_cls_repair` keep the old name so existing data keeps working.)

## Recommended repair workflow
Use this when the classifier keeps predicting `melanocytic_nevus`.

The repair script downloads and merges:
- `kmader/skin-cancer-mnist-ham10000`
- `andrewmvd/isic-2019`
- `mahdavi1202/skin-cancer` (PAD-UFES-20)

It keeps the 7 classes currently supported by the app, ignores rows from any source
that don't map to one of them (e.g. ISIC classes outside that set, or PAD-UFES-20's
SCC/Bowen's disease), builds a balanced YOLO classification dataset, trains the
classifier at `imgsz=224`, evaluates it on a held-out test split, and exports
`best_ham.pt` plus a `test_metrics.json` report (accuracy, per-class precision/recall/F1,
confusion matrix).

## Colab steps
1. Open Google Colab and enable GPU runtime.
2. Upload `backend/colab/train_balanced_ham_isic_colab.py` (or clone this repo).
3. Upload your Kaggle token to Colab as `/root/.kaggle/kaggle.json` and run:
   ```bash
   mkdir -p /root/.kaggle
   chmod 600 /root/.kaggle/kaggle.json
   ```
4. Start the full repair pipeline:
   ```bash
   python train_balanced_ham_isic_colab.py
   ```

## Output
- Balanced dataset:
  - `/content/dermavision_cls_repair/balanced_yolo_cls`
- Training run:
  - `/content/dermavision_cls_repair/runs/balanced_ham_isic_cls`
- Exported model + metrics:
  - `/content/dermavision_cls_repair/export/best_ham.pt`
  - `/content/dermavision_cls_repair/export/test_metrics.json`

Copy `best_ham.pt` into `backend/` locally if you trained in Colab.

## Useful options
```bash
python train_balanced_ham_isic_colab.py --epochs 100 --target-train-per-class 3000
python train_balanced_ham_isic_colab.py --batch 128
```

Default `--batch` is 256, tuned to be safe on a free-tier Colab T4 (~15 GB VRAM).
Lower it to `128` or `64` if Colab runs out of GPU memory; raise it if you have more.

## EfficientNet comparison

`train_efficientnet_cls_colab.py` fine-tunes EfficientNet (via `timm`, default
`efficientnet_b3`) as an alternative to the YOLO-cls classifier above, for comparing
architectures on an identical split. **Fully self-contained** — paste the whole file
into a single Colab cell and run it, same as `train_balanced_ham_isic_colab.py`. It
does not import or depend on that other file at runtime; the dataset-building code
is intentionally duplicated, not shared, so a paste-one-file-into-one-cell workflow
keeps working. If `balanced_yolo_cls` doesn't exist yet at `--workdir`, it builds it
itself (same seed/split logic as the YOLO script); if it's already there (e.g. from
an earlier run persisted on Drive), it reuses it as-is so the split stays identical.

```bash
python train_efficientnet_cls_colab.py --workdir "$WORKDIR"
python train_efficientnet_cls_colab.py --workdir "$WORKDIR" --backbone efficientnet_b0 --batch 128
```

Default `--batch` is 64 (tuned for `efficientnet_b3` on a free-tier T4); raise it if
you switch `--backbone` to the smaller `efficientnet_b0`.

Output:
- `export/best_<backbone>.pt` — `torch.save`'d dict: `model_state_dict`, `classes`, `backbone`, `imgsz`
- `export/test_metrics_<backbone>.json` — same format as `test_metrics.json`, for direct comparison
- Weights are also auto-copied into `--backend-dir` (default `backend/`), same as the YOLO script

Early recorded results (`TODO.md`, same 1028-sample test split): YOLOv8n-cls 71.3%
accuracy / melanoma recall 0.68, YOLO26n-cls 71.7% / 0.705, EfficientNet-B0 72.9% / 0.71.
The full experiment log (B3, B5, distillation, ConvNeXt, ensembles) is in `TODO.md`.

## Current production Stage B

Ensemble of EfficientNet-B3 + ConvNeXt-Tiny, weights 0.5/0.5 (deployed 2026-08-25):
84.2% accuracy, melanoma recall 0.88, mel→nev 14/200, nev→mel 27/200 on the original
split. Those numbers are inflated by `lesion_id` leakage: on the lesion-clean subset
(`evaluate_clinical_metrics_colab.py`, 2026-09-13) malignant AUROC is ~0.91 and melanoma
recall ~0.78. `train_lesion_grouped_ensemble_colab.py` is the planned fix.

## Script index

| Script | Stage | Status |
|---|---|---|
| `train_stage_a_detect_colab.py` | A — detector (ISIC 2018 Task 1 masks → boxes) | production `best.pt` |
| `train_stage_a_detect_vasc_colab.py` | A — detector + weak-box `vascular_lesion` images | rolled back, needs revision before reuse |
| `train_ham10000_colab.py` | B — YOLO-cls, HAM10000 only | legacy |
| `train_balanced_ham_isic_colab.py` | B — YOLO-cls, HAM10000 + ISIC 2019 + PAD-UFES-20 | legacy baseline |
| `train_efficientnet_cls_colab.py` | B — EfficientNet (B0/B3/B5) | B3 in production ensemble |
| `train_altbackbone_cls_colab.py` | B — alternative backbones (ConvNeXt-Tiny) | ConvNeXt-Tiny in production ensemble |
| `calibrate_ensemble_efficientnet_colab.py` | B — temperature scaling + B3/B5 blend sweep | superseded |
| `distill_ensemble_efficientnet_colab.py` | B — distillation into a single B5 | rejected |
| `ensemble_crossarch_colab.py` | B — B3 + ConvNeXt blend sweep (measurement only) | selected the production 0.5/0.5 blend |
| `audit_lesion_split_colab.py` | B — lesion-disjoint re-evaluation (measurement only) | **flawed**: its new test split can contain production training images, see `TODO.md` |
| `evaluate_clinical_metrics_colab.py` | B — clinical metrics of the production ensemble (measurement only) | run 2026-09-13, confirmed leakage |
| `train_lesion_grouped_ensemble_colab.py` | B — retrain B3 + ConvNeXt-Tiny on a `lesion_id`-grouped split + clinical eval + head-to-head vs production | run 2026-09-13: acc 72.6%, malignant AUROC 0.886; head-to-head pending |
| `explore_scin_dataset.py` | C — SCIN exploration | archived, Stage C dropped 2026-09-13 |

## Clinical metrics (`evaluate_clinical_metrics_colab.py`)

Measurement only, no retraining. Loads `best_efficientnet_b3.pt` + `best_convnext_tiny.pt`,
runs the 0.5/0.5 ensemble on the original `balanced_yolo_cls` val/test split and reports:

- a baseline guard (test accuracy must reproduce the documented 84.2%, otherwise the
  checkpoints don't belong to this split)
- everything split by modality: `PAT_*` files (PAD-UFES-20, clinical smartphone photos) vs
  the rest (HAM10000 / ISIC 2019 dermoscopy)
- a **lesion-clean** subset of the test split: images whose `lesion_id` has no photo in
  train/val (the correct leakage check for already-trained checkpoints)
- argmax metrics (accuracy, balanced accuracy, macro F1, melanoma recall, mel<->nev) with 95% CI
- binary tasks matching the frontend risk tiers (`malignant` = melanoma + BCC,
  `needs_consultation` = + actinic keratoses, `melanoma`): AUROC and ISIC 2024 pAUC above
  80% TPR with bootstrap CI, plus operating points for 90/95/98% sensitivity (thresholds
  picked on val, applied to test) with false alarms per 100 benign lesions and benign
  lesions flagged per detected cancer at assumed prevalences
- calibration (ECE, reliability plot) and how well the backend uncertainty flag works

```python
sys.argv = ["evaluate_clinical_metrics_colab.py",
            "--workdir", "/content/drive/MyDrive/dermavision_cls_repair",
            # optional, quantifies the contamination of the earlier audit:
            "--lesion-safe-dir", "/content/drive/MyDrive/dermavision_lesion_audit/lesion_safe_cls_test500"]
main()
```

Needs the raw Kaggle downloads for `lesion_id` metadata (downloaded to `<workdir>/raw` if
missing). Outputs go to `<workdir>/export/clinical_metrics/`: `clinical_metrics_summary.json`,
`roc_malignant_by_modality.png`, `reliability_original_test.png`.

## Lesion-grouped retraining (`train_lesion_grouped_ensemble_colab.py`)

Retrains both ensemble members with their production recipes; only the split changes. Every
lesion (HAM10000/ISIC 2019 `lesion_id`, PAD-UFES-20 `lesion_id`) lands in exactly one of
train/val/test (asserted before training). Val/test caps are 300 per class.

It exports `best_efficientnet_b3_lesiongrouped.pt` and `best_convnext_tiny_lesiongrouped.pt`
(same checkpoint format the backend loads), then reports on the clean test split the same
metrics as `evaluate_clinical_metrics_colab.py`, plus temperature scaling fitted on the clean val
split and uncertainty-flag stats before/after. With `--production-dir` it also scores the
production ensemble and the new one on the "fair" subset (lesions neither saw in training;
the production split is replayed from the same code/seed) with paired bootstrap CIs.

Resumable: existing checkpoints in `--export-dir` are loaded instead of retrained. Expect
~2.5-3.5 h on a T4. Keep the dataset local and exports on Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
sys.argv = ["train_lesion_grouped_ensemble_colab.py",
            "--workdir", "/content/dermavision_lesion_grouped",
            "--export-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export",
            "--production-dir", "/content/drive/MyDrive/dermavision_cls_repair/export"]
main()
```

Output: `lesion_grouped_ensemble_summary.json` in `--export-dir`.

## Improved ensemble + ensemble-vs-single decision (`train_improved_ensemble_colab.py`)

Run 2 of the lesion-grouped work. Retrains B3 and ConvNeXt-Tiny against the overfitting seen in
run 1 and measures everything needed to choose between the ensemble and one model.

Training changes: no 3000-per-class train cap (more unique lesions), class-balanced sampling
that is uniform over lesions (not photos), SIIM-ISIC 2020 style augmentation (8 dihedral
orientations, shift/scale/rotate, colour, blur, cutout), AdamW wd 0.05, stochastic depth, EMA
weights, 15 epochs with warmup + cosine, checkpoint picked on clean-val balanced accuracy.
Post-hoc, fitted on clean val only: 8x TTA, per-model temperatures, ensemble weight and
temperature, sensitivity thresholds.

Leakage guard (runs before training; val/test are exactly run 1's selections, exclusions only
remove photos so run-1 checkpoints stay comparable):
1. lesion groups disjoint across splits (asserted),
2. PAD-UFES-20 patients: val/test photos of a patient with a train photo are excluded,
3. perceptual-hash near-duplicates in all 8 orientations (plus the rest of their lesion) excluded,
4. embedding audit for same-lesion photos without metadata: rate above a threshold calibrated
   at 1% false positives, detector sensitivity on known same-lesion pairs, and a strict test
   subset without the suspicious photos,
5. temperatures, weights, thresholds and the best single model chosen on val only.

Reports for B3, ConvNeXt and the ensemble (plain and TTA+calibrated): per-class
precision/recall/F1 with CIs, one-vs-rest AUROC, confusion matrices and top confusions,
malignant/needs_consultation/melanoma AUROC + pAUC and operating points, ECE, uncertainty flag,
dermoscopy vs smartphone. Decisions: paired bootstrap new vs run 1 (also with identical
post-processing, to isolate the training changes), new vs production on the fair subset,
ensemble vs the best single model with McNemar tests, error complementarity and CPU latency.

Tested locally on synthetic Kaggle-shaped data with planted leaks (renamed/flipped copies without
`lesion_id`, PAD patients with several lesions): every cross-split leak was excluded, no false
exclusions, resume after a killed run works, and the checkpoints load with the backend's loader.
Expect ~1-1.5 h on a T4 plus the dataset build (~20-35 min, reused when the split signature
matches). Resumable per epoch.

```python
from google.colab import drive
drive.mount('/content/drive')
sys.argv = ["train_improved_ensemble_colab.py",
            "--workdir", "/content/dermavision_lesion_grouped",
            "--export-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export_v2",
            "--baseline-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export",
            "--production-dir", "/content/drive/MyDrive/dermavision_cls_repair/export"]
main()
```

Outputs in `--export-dir`: `best_*_lesiongrouped_v2.pt`, `improved_ensemble_summary.json`,
`leakage_audit.json`, `test_predictions.csv` (per-photo predictions of every variant),
`improved_ensemble_config.json` (weights, temperatures, thresholds; TTA and temperatures need
backend support, the plain checkpoints work with the current backend).

## High-resolution run 3 (`train_highres_ensemble_colab.py`)

Follows run 2's findings (ensemble 0.5/0.5 without TTA beats both single models; ConvNeXt peaked at
epoch 3; pHash and embedding leakage checks were unreliable). Image-only by design (no patient
metadata, no NC-licensed foundation models).

- 384 px input for both models (dataset stored at <= 448 px), batch 32, channels_last + fp16.
- ConvNeXt-Tiny with layer-wise lr decay 0.85 (lowest lr scale ~0.05), 2 warmup epochs, drop path 0.2.
- EfficientNet-B3 trained for 20 epochs. No TTA; plain 0.5/0.5 ensemble as in the backend.
- Duplicate check with a data-calibrated threshold: 256-bit DCT hash in 8 orientations, positives are
  synthetic copies of train photos, negatives are nearest photos of another lesion and class; the
  threshold allows <= 0.2% false matches and its sensitivity is reported. A memorisation check
  (are excluded photos easier?) replaces the embedding audit.
- Paired comparisons on the same test photos: run 3 vs run 2 (ensemble and each model), a 4-model
  multi-resolution ensemble (run 2 + run 3), run 1, production (fair subset), ensemble vs best single.

```python
from google.colab import drive
drive.mount('/content/drive')
sys.argv = ["train_highres_ensemble_colab.py",
            "--workdir", "/content/dermavision_lesion_grouped",
            "--export-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export_v3",
            "--run2-dir", "/content/drive/MyDrive/dermavision_lesion_grouped/export_v2",
            "--production-dir", "/content/drive/MyDrive/dermavision_cls_repair/export"]
main()
```

Expect ~3-3.5 h on a T4 (resumable per epoch). Outputs: `best_*_highres_v3.pt`,
`highres_ensemble_summary.json`, `leakage_audit.json`, `test_predictions.csv`,
`highres_ensemble_config.json`.

## ISIC Archive data, run 4 (`build_isic_archive_manifest.py` + `train_isic_archive_ensemble_colab.py`)

Run 3's recipe unchanged, trained with ~28k extra dermoscopic photos from the ISIC Archive, so any
change against run 3 comes from the data.

1. `build_isic_archive_manifest.py` (local, metadata only) picks the photos and writes
   `data/isic_archive_new_images.csv.gz` (27,875 photos) and `data/isic_archive_current_images.csv.gz`
   (archive lesion ids of the ISIC 2019 photos we already have). Class mapping verified on run 3's
   test photos (98.8% agreement). Selection: all licenses, no SCC in situ, histopathology / confocal /
   serial imaging / expert consensus labels, no unknown-confirmation nevi, max 12,000 new nevi.
2. `train_isic_archive_ensemble_colab.py` mounts Google Drive automatically and writes everything to
   `MyDrive/dermavision_lesion_grouped/export_v4`. It downloads the selected photos from the ISIC S3
   bucket (resized to 448 px on the fly, ~15-40 min), saves them as `isic_archive_448.tar` on Drive for
   later sessions, adds them to train only (photos of any val/test lesion are dropped, asserted), keeps
   val/test identical to runs 1-3, trains B3 + ConvNeXt-Tiny at 384 px and compares paired with run 3
   (`export_v3`) and production. Primary result: test photos with a known lesion identity.

Before the first run upload the two manifest files to `MyDrive/dermavision_lesion_grouped/manifest/`
(the repository is private, so the GitHub fallback does not work). Then paste the script into a cell,
run it, and:

```python
sys.argv = ["train_isic_archive_ensemble_colab.py"]
main()
```

Expected time: ~1.7-2 h training on L4 (~1-1.3 h A100, ~3.5-4 h T4) plus ~1 h data preparation on the
first run. Outputs: `isic_archive_ensemble_summary.json`, `leakage_audit.json`, `test_predictions.csv`,
`isic_archive_ensemble_config.json`, `training_archive_photos.csv` (license and attribution of every added
photo, for citations), `best_*_isic_archive_v4.pt`.

## Bigger models, run 5 (`train_run5_max_ensemble_colab.py`)

Same data as run 4, different models: ConvNeXt-Small (`convnext_small.in12k_ft_in1k`, layer decay 0.92),
EfficientNetV2-M (`tf_efficientnetv2_m.in21k_ft_in1k`, pretrained at 384 px) and EfficientNet-B3, all at
384 px and trained longer (25-28 epochs, patience 8-9). Target: accuracy **and** balanced accuracy >= 80%.

Each model is saved twice, at its best epoch by clean-val balanced accuracy and after the last epoch.
Everything is then chosen on the clean validation set only: the checkpoint per model, then all 7
combinations (3 single, 3 pairs, 1 triple) with equal weights ranked by `0.5 * (accuracy + balanced
accuracy)`, then - for the winning combination alone - the ensemble weights (simplex grid) and per-class
logit offsets (regularised coordinate ascent). On the test set all 7 combinations are reported, plus
paired comparisons against run 4 (`export_v4`), run 3 (`export_v3`) and production, and the CPU time and
peak RSS of each combination measured in a fresh process, for the 2.25 GB VPS.

Runs 3-4 models are never mixed into the selection, only used as reference rows. The dataset, archive tar
and manifest are the run 4 ones, so nothing is downloaded again.

```python
sys.argv = ["train_run5_max_ensemble_colab.py"]
main()
```

Expected time on A100: ~2.5-3 h (ConvNeXt-Small ~40-45 min, EfficientNetV2-M ~50-60 min, B3 ~25 min,
evaluation ~20-30 min), roughly twice that on L4. Outputs in `MyDrive/dermavision_lesion_grouped/export_v5`:
`run5_ensemble_summary.json`, `run5_ensemble_config.json`, `leakage_audit.json`, `test_predictions.csv`,
`best_*_run5.pt` and `best_*_run5_last.pt`. Useful flags: `--models` (train a subset), `--retrain`,
`--weight-grid-step`, `--class-bias-l2`.

## Seeds, weight averaging and FixRes, run 6 (`train_run6_seeds_fixres_colab.py`)

Same data and same val/test photos as runs 4-5; only the training procedure changes, chasing the
missing 2.8 pp of accuracy. ConvNeXt-Small is trained three times (seeds 42 / 1337 / 2024) and the
probabilities are averaged, EfficientNet-B3 is reused from `export_v5` as the second vote (kept for
melanoma sensitivity), and each model is saved three times: best epoch, last epoch and an SWA average
of the EMA weights over the last part of the schedule (BatchNorm statistics are recalibrated, which
matters for B3). Each model's val-best checkpoint is then optionally fine-tuned for a few epochs at
448 px and evaluated there (FixRes); the dataset stores 448 px images, so this upscales a little and
validation decides whether the 448 variant is used at all.

Selection happens on the clean validation set only and never fits anything: one checkpoint variant per
model, then all 15 combinations with **equal weights** (run 5 measured that val-fitted weights and class
offsets cost 2 pp of balanced accuracy on the test set). The test set reports every combination, paired
comparisons against the run 5 deployment candidate, the run 5 single model and run 4, per-class metrics,
and CPU time plus peak RSS per combination. Unlike run 5 it also writes `val_predictions.csv`.

```python
sys.argv = ["train_run6_seeds_fixres_colab.py"]
main()
```

Expected time on A100: ~3.5-4 h (3 x ~45 min for the seeds, ~10 min per FixRes fine-tune, B3 reused,
~30 min evaluation). Outputs in `MyDrive/dermavision_lesion_grouped/export_v6`: `run6_ensemble_summary.json`,
`run6_ensemble_config.json`, `leakage_audit.json`, `test_predictions.csv`, `val_predictions.csv`,
`best_*_run6*.pt`. Useful flags: `--models` (train a subset, e.g. one seed), `--retrain-b3`,
`--fixres-imgsz 0` (skip FixRes), `--swa-start-fraction`, `--retrain`.

## Specialist heads, run 7 (`train_run7_specialist_heads_colab.py`)

Run 6 measured where the remaining errors are: of 655 photos the pair predicts as actinic keratosis /
keratosis / BCC, **134 are wrong inside that triangle** (11.0 pp of accuracy), and 58 more are nevus vs
melanoma (4.8 pp). In 71% of the triangle errors the true class is ranked second, but the median margin
of the wrong class is 0.501, so the generalist is confidently wrong and a head on frozen features cannot
fix it. Run 7 therefore keeps two networks but changes what the second one is.

- **Model 1:** ConvNeXt-Small from run 6 (`best_cn42_run6.pt`), reused unchanged, 7 classes.
- **Model 2:** EfficientNet-B3 trained here with three heads on one backbone: 7 classes (so the pair
  behaves exactly as today and B3 keeps its melanoma vote), 3 classes for the keratinocyte triangle
  (trained at 448 px on a 640 px rebuild of the dataset, because that boundary is about fine texture),
  and 2 classes for nevus vs melanoma.
- **Inference:** the pair averages its 7-class probabilities; if the argmax lands in a group, the decision
  inside that group is blended with the matching head. The blend keeps the group's total probability
  mass, so routing never changes - which is why the keratinocyte head **cannot touch a melanoma
  decision**. The melanocytic head can, so its weight is chosen under a hard constraint that melanoma
  recall on clean val must not drop below the base pair.
- **Tuning** happens on the clean validation set only, with an acceptance rule: a knob (flip TTA, the two
  blending weights, an optional one-parameter class-prior correction) is used only if it gains at least
  `--min-val-gain` accuracy without costing more than `--max-bal-drop` balanced accuracy. If nothing
  helps, the reported system is the unchanged pair, so the floor is run 6's result.

The report includes the pair with and without each head, the routing effect in photos (routed, changed,
fixed, broken), paired comparisons against run 6 and run 4, and a plain 7-class export of the specialist
(`best_b3_run7_7class.pt`) that the existing ensemble backend can load as is.

```python
sys.argv = ["train_run7_specialist_heads_colab.py"]
main()
```

Expected time on A100: ~10 min for the 640 px rebuild, ~35-45 min for the specialist, ~25 min for tuning
and evaluation. Outputs in `MyDrive/dermavision_lesion_grouped/export_v7`: `run7_summary.json`,
`run7_config.json`, `leakage_audit.json`, `test_predictions.csv`, `val_predictions.csv`,
`best_b3mt_run7*.pt`, `best_b3_run7_7class.pt`. Useful flags: `--tri-imgsz`, `--hi-resize-to`,
`--lambda-tri`, `--lambda-mel`, `--subtask-every 2` (halves the specialist cost), `--no-tta`, `--retrain`.

## Longer schedule, real 640 px, sampling power and label cleaning, run 8 (`train_run8_longer_highres_colab.py`)

Run 8 attacks four recipe defects found by auditing run 6's own summary and the literature
(written up in `RESEARCH.md`, sections 13-15), not another architecture:

1. **Undertrained.** 51,947 training images, `samples_per_epoch` 14,000, best epoch 16 -> the model
   saw 238,000 samples, i.e. **4.6 passes**; with full class balancing about 25% of the nevus images
   were never drawn. The SIIM-ISIC 2020 winner trained each model on ~500k samples. This also makes
   run 4's "more data does not help" premature: the sample budget never changed, so the 27,790 extra
   photos added no compute.
2. **`class_balance_power` was hard-coded at 1.0** and never varied in six runs. Kang et al.
   (arXiv:1910.09217) rank full class balancing worst for overall accuracy and show it overfits the
   rare classes - which matches our balanced accuracy (0.7765) being above accuracy (0.7689).
3. **Storing at 448 px shrinks HAM10000**, whose native size is 600x450, so run 6's FixRes had no
   detail left to use.
4. **Label noise**, documented for these datasets by Cassidy et al. (2022) and the 2025 Scientific
   Data audit.

Pipeline: build the dataset at 640 px in a **separate directory**; drop confidently-mislabelled
training images using out-of-fold predictions from `--clean-folds` lesion-disjoint models; train
ConvNeXt-Small at 448 px for 45 epochs of 28,000 samples at power 0.7; then cRT - freeze the
backbone, cache features once and re-train only the linear head under several sampling powers,
accepting one on clean val only if accuracy rises while balanced accuracy and melanoma recall stay
within `--max-bal-drop` / `--max-melanoma-drop`. The deployment pair stays two networks: the new
ConvNeXt-Small plus the run 5/6 B3 (not retrained unless `--retrain-b3`).

Unlike runs 1-7 this file does **not** duplicate the dataset, leakage and evaluation code - it
imports `train_run6_seeds_fixres_colab.py` as a module, so that half is identical by construction
and the comparison stays paired. Keep both files side by side (or pass `--run6-script`). Run 6's
reference checkpoints are evaluated on a val/test copy written at 448 px, the resolution they were
trained at, so the comparison is not tilted towards run 8.

```python
sys.argv = ["train_run8_longer_highres_colab.py"]
exec(open("train_run8_longer_highres_colab.py").read())
```

Outputs in `MyDrive/dermavision_lesion_grouped/export_v8`: `run8_summary.json`, `run8_config.json`,
`label_cleaning.json`, `leakage_audit.json`, `test_predictions.csv`, `val_predictions.csv`,
`best_cn8_run8*.pt`. New relative to run 6: a coverage-accuracy curve with the threshold taken from
clean val, a per-source breakdown (HAM10000 / ISIC 2019 / PAD-UFES-20), and full seven-class
probability vectors **for every variant** in the CSVs. ~4 h on an A100. Pipeline smoke test:
`--clean-folds 0 --epochs 3 --samples-per-epoch 4000 --bootstrap 100`.

## Selective mode for the run 6 pair (`selective_mode_run6_pair_colab.py`)

Measures what the deployment pair (`best_cn42_run6.pt` + `best_b3_run6.pt`, equal weights)
scores when it is allowed to abstain. Run 6 saved the full seven-class probability vectors
only for the three-seed ensemble, so the pair's confidence (its largest class probability)
had to be recomputed; this script does that and nothing else - no training, no selection on
the test set.

The confidence threshold is a quantile of the **clean validation** confidences and is applied
to the primary test subset unchanged, so the achieved test coverage differs from the target.
Picking the threshold on the test set would be tuning on the test set.

The photo lists come from run 6's own `val_predictions.csv` / `test_predictions.csv`, and every
file is checked, so the measurement either runs on exactly run 6's images or refuses to run. If
`/content` was wiped, the script rebuilds **only** val and test (~2.8k photos) through run 6's own
collection and split code - the ISIC Archive tar and manifest are not needed, because archive
photos only ever went into train - and stores them on Drive as `valtest_run6.tar` so the next
run just unpacks them. `--no-rebuild` turns that off.

```python
sys.argv = ["selective_mode_run6_pair_colab.py"]
exec(open("selective_mode_run6_pair_colab.py").read())
```

Needs `train_run6_seeds_fixres_colab.py` next to it (or `--run6-script`) and a Kaggle token if a
rebuild is required. ~4 min on an A100 once the photos are present. Output:
`selective_mode_summary.json` in the export dir. Result (2026-09-21): accuracy 0.8153 and
balanced accuracy 0.8283 at 90.1% coverage, against 0.7689 / 0.7765 at full coverage; at full
coverage it reproduces run 6's numbers to the digit. Useful flags: `--drive-root`, `--data-dir`,
`--rebuild-dir`, `--valtest-tar`, `--skip-download`, `--batch`, `--workers`.

## Deploying a trained classifier to the backend

`backend/main.py` picks the Stage B backend via `DERMAVISION_CLASSIFICATION_BACKEND`:
- `yolo` (default): expects a YOLO-cls checkpoint (`best_ham.pt`) at `DERMAVISION_CLASSIFICATION_MODEL_PATH`.
- `efficientnet`: expects a `timm` state-dict checkpoint (EfficientNet or ConvNeXt; the
  backbone name is stored in the checkpoint) at `DERMAVISION_CLASSIFICATION_MODEL_PATH`.
- `ensemble`: weighted softmax average over several `timm` checkpoints.

Production configuration in `backend/.env`:
```
DERMAVISION_CLASSIFICATION_BACKEND=ensemble
DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS=best_efficientnet_b3.pt,best_convnext_tiny.pt
DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS=0.5,0.5
```
and make sure `timm`/`torch`/`torchvision` are installed (`pip install -r requirements.txt`).
