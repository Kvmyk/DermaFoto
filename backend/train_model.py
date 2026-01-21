from ultralytics import YOLO
import torch
import os

def train():
    # 1. Check for GPU (RTX 4060)
    if torch.cuda.is_available():
        print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("⚠️ GPU not detected. Training will be slow on CPU.")
        device = 'cpu'

    # 2. Load the model
    # 'yolov8n.pt' is the smallest model (nano), ideal for mobile/laptop inference later.
    # It will download automatically on first run.
    model = YOLO('yolov8n.pt')  

    # 3. Dataset Configuration
    # You need a 'data.yaml' file that points to your images.
    # Example structure of data.yaml:
    # path: ../datasets/skin-lesions  # dataset root dir
    # train: images/train  # train images (relative to 'path') 
    # val: images/val  # val images (relative to 'path')
    # nc: 1  # number of classes
    # names: ['lesion']  # class names
    
    data_config = "backend/dataset/data.yaml"
    
    if not os.path.exists(data_config):
        print(f"❌ Error: '{data_config}' not found.")
        print("Please create a data.yaml file pointing to your dataset.")
        print("You can download skin lesion datasets from Roboflow Universe in YOLOv8 format.")
        return

    # 4. Start Training
    print("🚀 Starting training...")
    results = model.train(
        data=data_config,
        epochs=50,          # Adjust based on your needs
        imgsz=640,          # Standard image size
        batch=16,           # Adjust based on VRAM (8GB should handle 16-32)
        device=device,
        project="dermavision_training",
        name="yolov8n_skin",
        exist_ok=True       # Overwrite existing experiment
    )

    print("✅ Training complete!")
    print(f"Best model saved at: {results.save_dir}/weights/best.pt")
    print("Copy this 'best.pt' file to your backend directory for the app to use.")

if __name__ == '__main__':
    train()
