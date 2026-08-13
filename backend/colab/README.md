# DermaVision classifier training on Google Colab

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

Recorded results so far (`TODO.md`, same 1028-sample test split): YOLOv8n-cls 71.3%
accuracy / melanoma recall 0.68, YOLO26n-cls 71.7% / 0.705, EfficientNet-B0 72.9% / 0.71
— but melanoma→`melanocytic_nevus` misclassifications (the clinically worst error)
went 14→21→20 across those three, so EfficientNet-B0 isn't an unambiguous win. B3
comparison pending.

## Deploying a trained classifier to the backend

`backend/main.py` picks the Stage B backend via `DERMAVISION_CLASSIFICATION_BACKEND`:
- `yolo` (default): expects a YOLO-cls checkpoint (`best_ham.pt`) at `DERMAVISION_CLASSIFICATION_MODEL_PATH`.
- `efficientnet`: expects a `train_efficientnet_cls_colab.py` checkpoint (default path
  `best_efficientnet_b3.pt`) at `DERMAVISION_CLASSIFICATION_MODEL_PATH`.

To try an EfficientNet checkpoint locally/on the VPS, in `backend/.env`:
```
DERMAVISION_CLASSIFICATION_BACKEND=efficientnet
DERMAVISION_CLASSIFICATION_MODEL_PATH=best_efficientnet_b3.pt
```
and make sure `timm`/`torch`/`torchvision` are installed (`pip install -r requirements.txt`).
