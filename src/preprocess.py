"""
preprocess.py
-------------
Image preprocessing utilities for the Handwritten Digit Recognition project.
Handles both raw MNIST numpy arrays and real-world uploaded images.
"""

import cv2
import numpy as np
from PIL import Image
import io
from typing import Tuple, Union


def load_and_preprocess_mnist() -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray]
]:
    """
    Load and preprocess the MNIST dataset from TensorFlow/Keras.

    Returns:
        Tuple containing:
            - (x_train, y_train): Training data and labels
            - (x_test, y_test): Test data and labels

    Notes:
        - Pixel values are normalized to [0, 1]
        - Images are reshaped to (N, 28, 28, 1) for CNN input
    """
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Expand dims: (N, 28, 28) -> (N, 28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train), (x_test, y_test)


def preprocess_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess a raw uploaded image for model inference.

    Pipeline:
        1. Decode bytes to numpy array
        2. Convert to grayscale
        3. Resize to 28x28
        4. Invert colors if background is dark (MNIST uses white digits on black)
        5. Normalize to [0, 1]
        6. Expand dims to (1, 28, 28, 1)

    Args:
        image_bytes: Raw bytes of the uploaded image file.

    Returns:
        np.ndarray of shape (1, 28, 28, 1) ready for model prediction.
    """
    # Decode bytes to numpy array via PIL
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("L")
    img_array = np.array(pil_image, dtype=np.uint8)

    # Resize to 28x28 using OpenCV INTER_AREA for downscaling
    img_resized = cv2.resize(img_array, (28, 28), interpolation=cv2.INTER_AREA)

    # Invert if background is white (mean > 127 means mostly white background)
    # MNIST format: white digit on black background
    if img_resized.mean() > 127:
        img_resized = 255 - img_resized

    # Normalize to [0, 1]
    img_normalized = img_resized.astype("float32") / 255.0

    # Expand to (1, 28, 28, 1)
    img_final = np.expand_dims(np.expand_dims(img_normalized, axis=-1), axis=0)

    return img_final


def preprocess_image_from_path(image_path: str) -> np.ndarray:
    """
    Preprocess an image from a file path for model inference.

    Args:
        image_path: Absolute or relative path to the image file.

    Returns:
        np.ndarray of shape (1, 28, 28, 1) ready for model prediction.
    """
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    return preprocess_uploaded_image(image_bytes)


def apply_threshold(image: np.ndarray, threshold: int = 128) -> np.ndarray:
    """
    Apply binary thresholding to sharpen digit boundaries.

    Args:
        image: Grayscale image as numpy array (values 0-255).
        threshold: Pixel value cutoff. Default 128.

    Returns:
        Binary thresholded image.
    """
    _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return binary
