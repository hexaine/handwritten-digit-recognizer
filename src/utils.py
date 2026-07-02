"""
utils.py
--------
Shared utility functions for plotting, evaluation metrics, and logging.
Used by training scripts, evaluation module, and notebooks.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from typing import List, Optional
import logging

# Configure module-level logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def setup_output_dirs(base_path: str = ".") -> dict:
    """
    Create output directories for saving plots and models.

    Args:
        base_path: Root directory of the project.

    Returns:
        dict with keys 'models', 'plots' pointing to created paths.
    """
    dirs = {
        "models": os.path.join(base_path, "models"),
        "plots": os.path.join(base_path, "plots"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
        logger.info(f"Directory ensured: {path}")
    return dirs


def plot_training_history(
    history,
    model_name: str = "Model",
    save_path: Optional[str] = None
) -> None:
    """
    Plot training and validation accuracy/loss curves.

    Args:
        history: Keras History object returned by model.fit().
        model_name: Label for the plot title.
        save_path: If provided, saves figure to this path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} – Training History", fontsize=14, fontweight="bold")

    # Accuracy plot
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss plot
    axes[1].plot(history.history["loss"], label="Train Loss", linewidth=2, color="tomato")
    axes[1].plot(history.history["val_loss"], label="Val Loss", linewidth=2, linestyle="--", color="darkorange")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Training history plot saved: {save_path}")

    plt.show()
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    model_name: str = "Model",
    save_path: Optional[str] = None
) -> None:
    """
    Plot a styled confusion matrix heatmap.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: List of class label strings. Defaults to 0–9 for MNIST.
        model_name: Label for the plot title.
        save_path: If provided, saves figure to this path.
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5
    )
    plt.title(f"{model_name} – Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix saved: {save_path}")

    plt.show()
    plt.close()


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> str:
    """
    Print and return sklearn classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        model_name: Label for the header.

    Returns:
        Classification report as a string.
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=[str(i) for i in range(10)]
    )
    print(f"\n{'='*60}")
    print(f"  {model_name} – Classification Report")
    print(f"{'='*60}")
    print(report)
    return report


def plot_sample_predictions(
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_samples: int = 16,
    model_name: str = "Model",
    save_path: Optional[str] = None
) -> None:
    """
    Display a grid of sample test images with true vs. predicted labels.

    Args:
        x_test: Test images of shape (N, 28, 28, 1).
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        n_samples: Number of samples to display (must be a perfect square or ≤ 16).
        model_name: Label for the plot title.
        save_path: If provided, saves figure to this path.
    """
    n_cols = 4
    n_rows = n_samples // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 3))
    fig.suptitle(f"{model_name} – Sample Predictions", fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i >= n_samples:
            ax.axis("off")
            continue

        ax.imshow(x_test[i].squeeze(), cmap="gray")
        color = "green" if y_true[i] == y_pred[i] else "red"
        ax.set_title(f"True: {y_true[i]}  Pred: {y_pred[i]}", color=color, fontsize=9)
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Sample predictions plot saved: {save_path}")

    plt.show()
    plt.close()


def compare_models(
    metrics_v1: dict,
    metrics_v2: dict,
    save_path: Optional[str] = None
) -> None:
    """
    Bar chart comparing key metrics between Model V1 and Model V2.

    Args:
        metrics_v1: Dict with keys 'accuracy', 'loss' for V1.
        metrics_v2: Dict with keys 'accuracy', 'loss' for V2.
        save_path: If provided, saves figure to this path.
    """
    labels = ["Test Accuracy", "Test Loss"]
    v1_vals = [metrics_v1["accuracy"], metrics_v1["loss"]]
    v2_vals = [metrics_v2["accuracy"], metrics_v2["loss"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, v1_vals, width, label="CNN V1 (Simple)", color="steelblue")
    bars2 = ax.bar(x + width / 2, v2_vals, width, label="CNN V2 (Improved)", color="seagreen")

    ax.set_title("Model Comparison: V1 vs V2", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.bar_label(bars1, fmt="%.4f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.4f", padding=3, fontsize=9)
    ax.set_ylim(0, max(max(v1_vals), max(v2_vals)) * 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Model comparison plot saved: {save_path}")

    plt.show()
    plt.close()
