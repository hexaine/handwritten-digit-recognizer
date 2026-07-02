"""
train_v1.py
-----------
Train CNN Version 1: a simple baseline CNN on MNIST.
Tracks experiment with MLflow and saves the trained model.

Architecture:
    Conv2D(32) -> MaxPooling -> Conv2D(64) -> MaxPooling
    -> Flatten -> Dense(128) -> Output(10, softmax)

Usage:
    python training/train_v1.py
"""

import os
import sys
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import mlflow
import mlflow.keras

# Add project root to path for local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import load_and_preprocess_mnist
from src.utils import (
    setup_output_dirs,
    plot_training_history,
    plot_confusion_matrix,
    print_classification_report,
    plot_sample_predictions,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Hyperparameters ──────────────────────────────────────────────────────────
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
OPTIMIZER_NAME = "adam"
MODEL_NAME = "cnn_v1"
NUM_CLASSES = 10


def build_cnn_v1() -> tf.keras.Model:
    """
    Build and compile the simple CNN V1 model.

    Returns:
        Compiled tf.keras.Model.
    """
    model = models.Sequential(
        [
            # Block 1
            layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                          input_shape=(28, 28, 1), name="conv1"),
            layers.MaxPooling2D((2, 2), name="pool1"),

            # Block 2
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
            layers.MaxPooling2D((2, 2), name="pool2"),

            # Classifier head
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
        ],
        name="CNN_V1_Simple"
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train() -> None:
    """
    Full training pipeline for CNN V1:
        1. Load and preprocess MNIST
        2. Build model
        3. Train with MLflow tracking
        4. Evaluate and save artifacts
    """
    logger.info("Starting CNN V1 training pipeline...")
    dirs = setup_output_dirs(base_path=os.path.join(os.path.dirname(__file__), ".."))

    # ── Load data ─────────────────────────────────────────────────────────────
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_mnist()
    logger.info(f"Data loaded — Train: {x_train.shape}, Test: {x_test.shape}")

    # ── MLflow experiment ──────────────────────────────────────────────────────
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("Handwritten_Digit_Recognition")

    with mlflow.start_run(run_name="CNN_V1_Simple"):

        # Log hyperparameters
        mlflow.log_params({
            "model_version": "v1",
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": OPTIMIZER_NAME,
            "architecture": "Simple_CNN",
        })

        # ── Build and summarize model ──────────────────────────────────────────
        model = build_cnn_v1()
        model.summary(print_fn=logger.info)

        # ── Train ─────────────────────────────────────────────────────────────
        logger.info("Training CNN V1...")
        history = model.fit(
            x_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=0.1,
            verbose=1,
        )

        # ── Evaluate ──────────────────────────────────────────────────────────
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        logger.info(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.4f}")

        # Log metrics to MLflow
        mlflow.log_metrics({
            "test_accuracy": test_accuracy,
            "test_loss": test_loss,
            "val_accuracy": max(history.history["val_accuracy"]),
            "val_loss": min(history.history["val_loss"]),
        })

        # Log per-epoch metrics
        for epoch, (acc, loss, val_acc, val_loss) in enumerate(
            zip(
                history.history["accuracy"],
                history.history["loss"],
                history.history["val_accuracy"],
                history.history["val_loss"],
            )
        ):
            mlflow.log_metrics(
                {"epoch_accuracy": acc, "epoch_loss": loss,
                 "epoch_val_accuracy": val_acc, "epoch_val_loss": val_loss},
                step=epoch,
            )

        # ── Confusion matrix & report ──────────────────────────────────────────
        y_pred_probs = model.predict(x_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)

        print_classification_report(y_test, y_pred, model_name="CNN V1")

        # ── Save plots ────────────────────────────────────────────────────────
        history_plot = os.path.join(dirs["plots"], "v1_training_history.png")
        cm_plot = os.path.join(dirs["plots"], "v1_confusion_matrix.png")
        samples_plot = os.path.join(dirs["plots"], "v1_sample_predictions.png")

        plot_training_history(history, model_name="CNN V1", save_path=history_plot)
        plot_confusion_matrix(y_test, y_pred, model_name="CNN V1", save_path=cm_plot)
        plot_sample_predictions(x_test, y_test, y_pred, model_name="CNN V1", save_path=samples_plot)

        mlflow.log_artifact(history_plot)
        mlflow.log_artifact(cm_plot)
        mlflow.log_artifact(samples_plot)

        # ── Save model ────────────────────────────────────────────────────────
        model_save_path = os.path.join(dirs["models"], "cnn_v1.keras")
        model.save(model_save_path)
        logger.info(f"Model saved: {model_save_path}")

        # Log model artifact to MLflow
        mlflow.keras.log_model(
            model,
            artifact_path="cnn_v1_model",
            registered_model_name="CNN_V1_Simple",
        )

        logger.info(
            f"CNN V1 run complete — Accuracy: {test_accuracy:.4f}, Loss: {test_loss:.4f}"
        )


if __name__ == "__main__":
    train()
