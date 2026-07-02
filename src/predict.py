"""
predict.py
----------
Inference module for the Handwritten Digit Recognition project.
Loads a trained Keras model and runs predictions on preprocessed images.
"""

import os
import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


def load_model(model_path: str):
    """
    Load a Keras model from disk.

    Args:
        model_path: Path to the .keras model file.

    Returns:
        Loaded tf.keras.Model instance.

    Raises:
        FileNotFoundError: If model file does not exist.
    """
    import tensorflow as tf

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    model = tf.keras.models.load_model(model_path)
    logger.info(f"Model loaded from: {model_path}")
    return model


def predict_digit(
    model,
    image: np.ndarray
) -> Tuple[int, float]:
    """
    Predict the digit class and confidence for a preprocessed image.

    Args:
        model: Loaded Keras model.
        image: Preprocessed image of shape (1, 28, 28, 1), values in [0, 1].

    Returns:
        Tuple of (predicted_class: int, confidence_percent: float).
    """
    probabilities = model.predict(image, verbose=0)  # shape: (1, 10)
    predicted_class = int(np.argmax(probabilities, axis=1)[0])
    confidence = float(np.max(probabilities) * 100)

    logger.debug(f"Prediction: {predicted_class}, Confidence: {confidence:.2f}%")
    return predicted_class, confidence


def predict_batch(
    model,
    images: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run batch inference on multiple preprocessed images.

    Args:
        model: Loaded Keras model.
        images: Batch of images of shape (N, 28, 28, 1), values in [0, 1].

    Returns:
        Tuple of (predicted_classes: np.ndarray, confidences: np.ndarray).
    """
    probabilities = model.predict(images, verbose=0)  # shape: (N, 10)
    predicted_classes = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1) * 100
    return predicted_classes, confidences


def get_best_model_path(models_dir: str = "models") -> Optional[str]:
    """
    Return the path to the best available model.
    Prefers cnn_v2.keras over cnn_v1.keras.

    Args:
        models_dir: Directory containing .keras model files.

    Returns:
        Path string to the best model, or None if no model found.
    """
    v2_path = os.path.join(models_dir, "cnn_v2.keras")
    v1_path = os.path.join(models_dir, "cnn_v1.keras")

    if os.path.exists(v2_path):
        logger.info("Using CNN V2 (Improved) for inference.")
        return v2_path
    elif os.path.exists(v1_path):
        logger.info("Using CNN V1 (Simple) for inference.")
        return v1_path
    else:
        logger.warning("No trained model found in models/ directory.")
        return None
