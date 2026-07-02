"""
app.py
------
FastAPI deployment application for Handwritten Digit Recognition.

Endpoints:
    GET  /           → Root info page
    GET  /health     → Health check with model status
    POST /predict    → Upload an image and receive digit prediction

Usage:
    uvicorn deployment.app:app --host 0.0.0.0 --port 8000 --reload
    # or from project root:
    uvicorn deployment.app:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add project root to path for local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import load_model, predict_digit, get_best_model_path
from src.preprocess import preprocess_uploaded_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ── Global model state ─────────────────────────────────────────────────────────
_model = None
_model_path: str = ""
_startup_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler.
    Loads the model on startup and releases resources on shutdown.
    """
    global _model, _model_path, _startup_time

    _startup_time = time.time()
    logger.info("FastAPI application starting up...")

    # Resolve model path relative to project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_dir = os.path.join(project_root, "models")

    model_path = get_best_model_path(models_dir)

    if model_path:
        _model = load_model(model_path)
        _model_path = model_path
        logger.info(f"Model loaded: {model_path}")
    else:
        logger.warning(
            "No trained model found. Train a model first using:\n"
            "  python training/train_v1.py\n"
            "  python training/train_v2.py"
        )

    yield  # Application runs here

    logger.info("FastAPI application shutting down...")
    _model = None


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Handwritten Digit Recognition API",
    description=(
        "CNN-based REST API for recognizing handwritten digits (0–9) from uploaded images. "
        "Trained on the MNIST dataset using TensorFlow/Keras."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Response models ────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    prediction: int
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    uptime_seconds: float


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/", response_class=JSONResponse)
async def root() -> dict[str, Any]:
    """
    Root endpoint returning API metadata and usage instructions.
    """
    return {
        "api": "Handwritten Digit Recognition API",
        "version": "1.0.0",
        "description": "CNN-based digit recognition trained on MNIST.",
        "endpoints": {
            "GET /": "This info page",
            "GET /health": "Health check and model status",
            "POST /predict": "Upload an image to get digit prediction",
        },
        "usage_example": (
            "curl -X POST http://localhost:8000/predict "
            "-F 'file=@digit.png'"
        ),
    }


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    Returns model load status and application uptime.
    """
    uptime = time.time() - _startup_time if _startup_time else 0.0
    return HealthResponse(
        status="healthy" if _model is not None else "degraded",
        model_loaded=_model is not None,
        model_path=_model_path,
        uptime_seconds=round(uptime, 2),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """
    Predict the digit in an uploaded image.

    Accepts:
        - PNG, JPEG, BMP, GIF, or any OpenCV-compatible image format.

    Returns:
        JSON with:
            - prediction (int): Recognized digit 0–9
            - confidence (float): Model confidence as a percentage (0–100)

    Raises:
        503 if no model is loaded.
        422 if the uploaded file cannot be processed.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No model is loaded. Please train a model first:\n"
                "  python training/train_v1.py  OR\n"
                "  python training/train_v2.py"
            ),
        )

    # Validate file type
    allowed_content_types = {
        "image/png", "image/jpeg", "image/jpg",
        "image/bmp", "image/gif", "image/tiff"
    }
    if file.content_type and file.content_type not in allowed_content_types:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type: {file.content_type}. Use PNG or JPEG.",
        )

    try:
        image_bytes = await file.read()

        if len(image_bytes) == 0:
            raise HTTPException(status_code=422, detail="Uploaded file is empty.")

        # Preprocess: grayscale, resize 28x28, normalize, invert if needed
        processed_image = preprocess_uploaded_image(image_bytes)

        # Predict
        digit, confidence = predict_digit(_model, processed_image)

        logger.info(
            f"Prediction: {digit} | Confidence: {confidence:.2f}% | "
            f"File: {file.filename}"
        )

        return PredictionResponse(
            prediction=digit,
            confidence=round(confidence, 2)
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(exc)}"
        )


# ── Dev runner ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "deployment.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
