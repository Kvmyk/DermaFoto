# DermaVision classifier training on Google Colab

## Recommended repair workflow
Use this when the classifier keeps predicting `melanocytic_nevus`.

The repair script downloads and merges:
- `kmader/skin-cancer-mnist-ham10000`
- `andrewmvd/isic-2019`

It keeps the 7 classes currently supported by the app, ignores ISIC classes outside
that set, builds a balanced YOLO classification dataset, trains the classifier, and
exports `best_ham.pt`.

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
- Exported model:
  - `/content/dermavision_cls_repair/export/best_ham.pt`

Copy `best_ham.pt` into `backend/` locally if you trained in Colab.

## Useful options
```bash
python train_balanced_ham_isic_colab.py --epochs 100 --target-train-per-class 3000
python train_balanced_ham_isic_colab.py --batch 32
```

Default training is tuned for about 15 GB VRAM: `batch=1024`, `workers=12`.
Lower `--batch` to `768`, `512`, or `256` if Colab runs out of GPU memory.
