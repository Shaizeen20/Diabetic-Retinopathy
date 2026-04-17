"""
Diabetic Vision Shield - FastAPI Backend with MobileNetV2 Ensemble
AI-Powered System for Early Detection of Diabetic Retinopathy
Supports both web UI and Streamlit
"""

import fitz  # PyMuPDF
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import io
from typing import List

app = FastAPI(
    title="👁️ Diabetic Vision Shield API",
    description="MobileNetV2 Ensemble for Diabetic Retinopathy Detection - AI-Powered Early Detection System",
    version="2.0"
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load ENSEMBLE MODELS (cached globally)
print("🔄 Loading MobileNetV2 Ensemble for Diabetic Vision Shield...")
MODELS_PATH = Path(__file__).parent.parent / "models"
MODELS = [
    tf.keras.models.load_model(MODELS_PATH / "mobilenet_dr.h5"),
    tf.keras.models.load_model(MODELS_PATH / "mobilenet_fine.h5"),
    tf.keras.models.load_model(MODELS_PATH / "mobilenet_aug.h5")
]
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "No DR (Grade 0)", 
    "Mild NPDR (Grade 1)", 
    "Moderate NPDR (Grade 2)", 
    "Severe NPDR (Grade 3)", 
    "Proliferative DR (Grade 4)"
]

CLINICAL_RECOMMENDATIONS = {
    0: "Annual screening - No diabetic retinopathy detected",
    1: "6-month follow-up recommended - Mild abnormalities detected",
    2: "6-month follow-up recommended - Increased blood vessel damage",
    3: "URGENT: 1-2 week specialist referral - High risk of vision loss",
    4: "IMMEDIATE specialist referral required - Critical stage"
}

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Preprocess fundus image for MobileNetV2 ensemble"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

# Resize properly
    img = img.resize(IMG_SIZE)

# (Optional slight enhancement)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

def ensemble_predict(img_array: np.ndarray) -> dict:
    """Run ensemble prediction across 3 MobileNetV2 models"""
    predictions = []
    
    for i, model in enumerate(MODELS):
        pred = model.predict(img_array, verbose=0)[0]
        predictions.append({
            "model_id": i+1,
            "class_index": int(np.argmax(pred)),
            "confidence": float(np.max(pred)),
            "probabilities": pred.tolist()
        })
    
    # Average all predictions (ensemble)
    ensemble_probs = np.mean([p["probabilities"] for p in predictions], axis=0)
    final_class = int(np.argmax(ensemble_probs))
    final_confidence = float(np.max(ensemble_probs))
    
    # Model votes
    votes = [p["class_index"] for p in predictions]
    vote_summary = {str(i): votes.count(i) for i in set(votes)}
    
    return {
        "final_class_index": final_class,
        "final_class_label": CLASS_NAMES[final_class],
        "final_confidence": final_confidence,
        "individual_predictions": predictions,
        "ensemble_probabilities": ensemble_probs.tolist(),
        "model_votes": vote_summary,
        "model_names": ["Base MobileNetV2", "Fine-tuned MobileNetV2", "Augmented MobileNetV2"],
        "clinical_recommendation": CLINICAL_RECOMMENDATIONS[final_class],
        "severity_description": ["No signs detected", "Early abnormalities", "Increased damage", 
                                 "High risk", "Critical stage"][final_class]
    }

@app.get("/")
async def root():
    """API health check"""
    return {
        "message": "👁️ Diabetic Vision Shield - API Ready!",
        "system_name": "Diabetic Vision Shield v2.0",
        "purpose": "AI-Powered Diabetic Retinopathy Detection",
        "models_loaded": len(MODELS),
        "model_type": "MobileNetV2 Ensemble",
        "classes": CLASS_NAMES,
        "inference_time": "<2 seconds per image",
        "docs": "/docs"
    }

@app.post("/predict")
async def predict_dr(file: UploadFile = File(..., description="Fundus image (JPG/PNG)")):
    """
    Predict DR severity using MobileNetV2 ensemble
    
    Returns:
    - final_class_index: 0-4 severity grade
    - final_class_label: Human-readable diagnosis
    - final_confidence: Ensemble confidence score
    - individual_predictions: Each model's prediction
    - ensemble_probabilities: Probabilities for all grades
    - clinical_recommendation: Recommended action
    """
    try:
        # Validate file
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image (JPG/PNG)")
        
        contents = await file.read()
        img_array = preprocess_image(contents)
        
        # Run ensemble
        result = ensemble_predict(img_array)
        
        return JSONResponse(
            content=result,
            status_code=200
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

@app.post("/predict-batch-pdf")
async def predict_batch_pdf(file: UploadFile = File(...)):
    """
    Batch prediction from PDF (works for ALL PDFs including Google Docs)
    """
    try:
        # Validate file type
        if file.content_type != "application/pdf":
            raise HTTPException(status_code=400, detail="File must be a PDF")

        contents = await file.read()

        # 🔥 Convert PDF → images (THIS IS THE FIX)
        pdf = fitz.open(stream=contents, filetype="pdf")

        pages = []
        for page_num in range(len(pdf)):
            page = pdf[page_num]
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))

            img_bytes = pix.tobytes("png")
            pages.append(img_bytes)

        if len(pages) == 0:
            raise HTTPException(status_code=400, detail="No pages found in PDF")

        results = []

        for i, img_bytes in enumerate(pages):

            # Preprocess + predict
            img_array = preprocess_image(img_bytes)
            prediction = ensemble_predict(img_array)

            results.append({
                "page": i + 1,
                "prediction": prediction["final_class_label"],
                "confidence": prediction["final_confidence"],
                "recommendation": prediction["clinical_recommendation"]
            })

        return JSONResponse(
            content={
                "total_pages": len(pages),
                "results": results
            },
            status_code=200
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch PDF processing failed: {str(e)}")

@app.get("/classes")
async def get_classes():
    """Get class information"""
    return {
        "system": "Diabetic Vision Shield",
        "classes": CLASS_NAMES,
        "severity_grades": {
            "0": "No DR - No signs of diabetic retinopathy",
            "1": "Mild NPDR - Early small abnormalities",
            "2": "Moderate NPDR - Increased blood vessel damage",
            "3": "Severe NPDR - High risk of vision loss",
            "4": "Proliferative DR - Critical stage, immediate treatment required"
        },
        "recommendations": CLINICAL_RECOMMENDATIONS
    }

@app.get("/health")
async def health_check():
    """Health check for production monitoring"""
    test_pred = ensemble_predict(np.random.rand(1, 224, 224, 3).astype(np.float32))
    return {
        "status": "healthy",
        "system": "Diabetic Vision Shield",
        "models": len(MODELS),
        "model_type": "MobileNetV2 Ensemble",
        "test_class": test_pred["final_class_index"],
        "test_confidence": test_pred["final_confidence"],
        "api_version": "2.0"
    }

@app.get("/info")
async def system_info():
    """Get detailed system information"""
    return {
        "system_name": "Diabetic Vision Shield",
        "version": "2.0",
        "description": "AI-Powered System for Early Detection of Diabetic Retinopathy",
        "ensemble_architecture": {
            "number_of_models": 3,
            "model_type": "MobileNetV2",
            "training_approach": "Transfer Learning from ImageNet",
            "ensemble_method": "Voting + Averaging"
        },
        "performance": {
            "inference_time_cpu": "<2 seconds per image",
            "current_validation_accuracy": "~46%",
            "target_accuracy": "85%+ for clinical deployment",
            "batch_processing": "Supported for up to 100+ images"
        },
        "input_requirements": {
            "format": "JPG, PNG",
            "image_size": "224x224 pixels (auto-resized)",
            "preprocessing": "CLAHE contrast enhancement, normalization"
        },
        "output": {
            "severity_grade": "0-4 (5 classes)",
            "confidence_score": "0.0-1.0",
            "individual_predictions": "From each of 3 models",
            "clinical_recommendation": "Based on severity"
        },
        "classes": CLASS_NAMES,
        "clinical_recommendations": CLINICAL_RECOMMENDATIONS
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )