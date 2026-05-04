# HAM10000 training on Google Colab

## What this replaces
This script replaces the old local YOLO detection training workflow.

## Colab steps
1. Open Google Colab and enable GPU runtime.
2. Upload `backend/colab/train_ham10000_colab.py` (or clone this repo).
3. Upload your Kaggle token to Colab as `/root/.kaggle/kaggle.json` and run:
   ```bash
   chmod 600 /root/.kaggle/kaggle.json
   ```
4. Install required packages and start training:
   ```bash
   pip install -q ultralytics pandas scikit-learn pillow tqdm kaggle
   python train_ham10000_colab.py --epochs 40 --imgsz 224 --batch 64
   ```

## Output
- Model is saved at:
  - `/content/dermavision_ham10000/ham10000_cls/weights/best.pt`
- A copy is exported to:
  - `/content/export/best.pt`

Copy that `best.pt` into `backend/` locally (or set `DERMAVISION_MODEL_PATH`).
