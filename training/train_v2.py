"""
train_v2.py
-----------
Train CNN Version 2: an improved CNN with regularization and callbacks.
Tracks experiment with MLflow and saves the trained model.

Architecture:
    Conv2D(32) -> BN -> Conv2D(32) -> BN -> MaxPool -> Dropout(0.25)
    -> Conv2D(64) -> BN -> Conv2D(64) -> BN -> MaxPool -> Dropout(0.25)
    -> Conv2D(128) -> BN -> MaxPool -> Dropout(0.4)
    -> Flatten -> Dense(256) -> BN -> Dropout(0.5)
    -> Output(10, softmax)

Usage:
    python training/train_v2.py
"""

import os
import sys
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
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
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001
OPTIMIZER_NAME = "adam"
MODEL_NAME = "cnn_v2"
NUM_CLASSES = 10
EARLY_STOPPING_PATIENCE = 5
LR_REDUCE_PATIENCE = 3
LR_REDUCE_FACTOR = 0.5
MIN_LR = 1e-6


def build_cnn_v2() -> tf.keras.Model:
    """
    Build and compile the improved CNN V2 model.

    Uses:
        - More convolutional filters
        - Batch Normalization after each Conv2D
        - Dropout for regularization
        - Adam optimizer

    Returns:
        Compiled tf.keras.Model.
    """
    model = models.Sequential(
        [
            # ── Block 1 ───────────────────────────────────────────────────────
            layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                          input_shape=(28, 28, 1), name="conv1_1"),
            layers.BatchNormalization(name="bn1_1"),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1_2"),
            layers.BatchNormalization(name="bn1_2"),
            layers.MaxPooling2D((2, 2), name="pool1"),
            layers.Dropout(0.25, name="drop1"),

            # ── Block 2 ───────────────────────────────────────────────────────
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2_1"),
            layers.BatchNormalization(name="bn2_1"),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2_2"),
            layers.BatchNormalization(name="bn2_2"),
            layers.MaxPooling2D((2, 2), name="pool2"),
            layers.Dropout(0.25, name="drop2"),

            # ── Block 3 ───────────────────────────────────────────────────────
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3"),
            layers.BatchNormalization(name="bn3"),
            layers.MaxPooling2D((2, 2), name="pool3"),
            layers.Dropout(0.4, name="drop3"),

            # ── Classifier head ───────────────────────────────────────────────
            layers.Flatten(name="flatten"),
            layers.Dense(256, activation="relu", name="dense1"),
            layers.BatchNormalization(name="bn_dense"),
            layers.Dropout(0.5, name="drop_dense"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
        ],
        name="CNN_V2_Improved"
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_callbacks(checkpoint_path: str) -> list:
    """
    Build Keras training callbacks.

    Args:
        checkpoint_path: Path to save the best model checkpoint.

    Returns:
        List of keras.callbacks instances.
    """
    early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    lr_reducer = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=LR_REDUCE_FACTOR,
        patience=LR_REDUCE_PATIENCE,
        min_lr=MIN_LR,
        verbose=1,
    )

    model_checkpoint = callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    return [early_stop, lr_reducer, model_checkpoint]


def train() -> None:
    """
    Full training pipeline for CNN V2:
        1. Load and preprocess MNIST
        2. Build improved model
        3. Train with callbacks and MLflow tracking
        4. Evaluate and save all artifacts
    """
    logger.info("Starting CNN V2 training pipeline...")
    dirs = setup_output_dirs(base_path=os.path.join(os.path.dirname(__file__), ".."))

    # ── Load data ─────────────────────────────────────────────────────────────
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_mnist()
    logger.info(f"Data loaded — Train: {x_train.shape}, Test: {x_test.shape}")

    # ── MLflow experiment ──────────────────────────────────────────────────────
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("Handwritten_Digit_Recognition")

    with mlflow.start_run(run_name="CNN_V2_Improved"):

        # Log hyperparameters
        mlflow.log_params({
            "model_version": "v2",
            "epochs_max": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": OPTIMIZER_NAME,
            "architecture": "Improved_CNN_BN_Dropout",
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "lr_reduce_factor": LR_REDUCE_FACTOR,
            "lr_reduce_patience": LR_REDUCE_PATIENCE,
        })

        # ── Build model ────────────────────────────────────────────────────────
        model = build_cnn_v2()
        model.summary(print_fn=logger.info)

        # ── Callbacks ─────────────────────────────────────────────────────────
        checkpoint_path = os.path.join(dirs["models"], "cnn_v2_best_checkpoint.keras")
        training_callbacks = build_callbacks(checkpoint_path)

        # ── Train ─────────────────────────────────────────────────────────────
        logger.info("Training CNN V2...")
        history = model.fit(
            x_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=0.1,
            callbacks=training_callbacks,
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
            "actual_epochs": len(history.history["accuracy"]),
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

        print_classification_report(y_test, y_pred, model_name="CNN V2")

        # ── Save plots ────────────────────────────────────────────────────────
        history_plot = os.path.join(dirs["plots"], "v2_training_history.png")
        cm_plot = os.path.join(dirs["plots"], "v2_confusion_matrix.png")
        samples_plot = os.path.join(dirs["plots"], "v2_sample_predictions.png")

        plot_training_history(history, model_name="CNN V2", save_path=history_plot)
        plot_confusion_matrix(y_test, y_pred, model_name="CNN V2", save_path=cm_plot)
        plot_sample_predictions(x_test, y_test, y_pred, model_name="CNN V2", save_path=samples_plot)

        mlflow.log_artifact(history_plot)
        mlflow.log_artifact(cm_plot)
        mlflow.log_artifact(samples_plot)

        # ── Save final model ──────────────────────────────────────────────────
        model_save_path = os.path.join(dirs["models"], "cnn_v2.keras")
        model.save(model_save_path)
        logger.info(f"Model saved: {model_save_path}")

        # Register as best model in MLflow
        mlflow.keras.log_model(
            model,
            artifact_path="cnn_v2_model",
            registered_model_name="CNN_V2_Best",
        )

        logger.info(
            f"CNN V2 run complete — Accuracy: {test_accuracy:.4f}, Loss: {test_loss:.4f}"
        )


if __name__ == "__main__":
    train()
