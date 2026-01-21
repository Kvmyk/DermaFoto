from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
from PIL import Image
import io
import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="DermaVision API")

# CORS setup (allow frontend to communicate)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development, allow all. In production, specify frontend URL.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model
# Priority: Custom trained model > Pre-trained generic model
MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
    print("⚠️ 'best.pt' not found. Loading standard YOLOv8n (will detect generic objects, not skin lesions).")
    print("   Please copy your trained model to the backend directory.")
    model = YOLO("yolov8n.pt")
else:
    print(f"✅ Loading custom model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

# Gemini Setup
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    print("⚠️ GEMINI_API_KEY not found in .env. LLM features will not work.")

class Detection(BaseModel):
    label: str
    confidence: float
    box: list[float]  # [x1, y1, x2, y2]
    description: str | None = None

class AnalysisResponse(BaseModel):
    detections: list[Detection]

@app.get("/")
def read_root():
    return {"status": "DermaVision API is running"}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Run inference
        results = model(image, conf=0.25)
        
        detections = []
        for result in results:
            for box in result.boxes:
                # Get basic info
                class_id = int(box.cls[0])
                label = model.names[class_id]
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist() # Coordinates
                
                detections.append(Detection(
                    label=label,
                    confidence=conf,
                    box=xyxy
                ))
        
        return AnalysisResponse(detections=detections)

    except Exception as e:
        print(f"Error analyzing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class DescriptionRequest(BaseModel):
    label: str

@app.post("/explain")
async def explain_condition(request: DescriptionRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Gemini API Key not configured")
    
    try:
        model_gemini = genai.GenerativeModel('gemini-2.5-flash-lite')
        prompt = (
            f"Jesteś asystentem dermatologicznym. Pacjent ma zmianę zidentyfikowaną przez algorytm jako '{request.label}'. "
            f"Napisz krótki, uspokajający opis (max 3 zdania) czym to może być i zasugeruj wizytę u lekarza w celu potwierdzenia. "
            f"Nie stawiaj diagnozy, tylko edukuj."
        )
        response = model_gemini.generate_content(prompt)
        return {"description": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini Error: {str(e)}")
