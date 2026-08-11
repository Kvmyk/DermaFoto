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
