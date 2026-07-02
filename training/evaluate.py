"""
evaluate.py
-----------
Evaluate and compare both trained CNN models (V1 and V2) on the MNIST test set.
Produces:
    - Side-by-side accuracy/loss comparison chart
    - Confusion matrices for both models
    - Classification reports for both models
    - Summary table printed to console

Usage:
    python training/evaluate.py
"""

import os
import sys
import logging
import numpy as np

# Add project root to path for local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import load_and_preprocess_mnist
from src.predict import load_model, predict_batch
from src.utils import (
    setup_output_dirs,
    plot_confusion_matrix,
    print_classification_report,
    plot_sample_predictions,
    compare_models,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def evaluate_model(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    dirs: dict
) -> dict:
    """
    Evaluate a single model and generate all output artifacts.

    Args:
        model: Loaded Keras model.
        x_test: Test images of shape (N, 28, 28, 1).
        y_test: Ground truth labels.
        model_name: Human-readable model label (e.g., 'CNN V1').
        dirs: Dict with output directories (from setup_output_dirs).

    Returns:
        Dict with 'accuracy' and 'loss' metrics.
    """
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    logger.info(f"{model_name} — Test Loss: {test_loss:.4f} | Accuracy: {test_accuracy:.4f}")

    y_pred, confidences = predict_batch(model, x_test)

    # Print classification report
    print_classification_report(y_test, y_pred, model_name=model_name)

    # Confusion matrix
    slug = model_name.lower().replace(" ", "_")
    cm_path = os.path.join(dirs["plots"], f"{slug}_confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred, model_name=model_name, save_path=cm_path)

    # Sample predictions
    samples_path = os.path.join(dirs["plots"], f"{slug}_sample_predictions.png")
    plot_sample_predictions(
        x_test, y_test, y_pred,
        model_name=model_name,
        save_path=samples_path
    )

    return {"accuracy": test_accuracy, "loss": test_loss}


def print_summary_table(metrics_v1: dict, metrics_v2: dict) -> None:
    """
    Print a formatted summary table comparing both models.

    Args:
        metrics_v1: Metrics dict for CNN V1.
        metrics_v2: Metrics dict for CNN V2.
    """
    print("\n" + "=" * 55)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 55)
    print(f"  {'Metric':<25} {'CNN V1':>10} {'CNN V2':>10}")
    print("-" * 55)
    print(f"  {'Test Accuracy':<25} {metrics_v1['accuracy']:>10.4f} {metrics_v2['accuracy']:>10.4f}")
    print(f"  {'Test Loss':<25} {metrics_v1['loss']:>10.4f} {metrics_v2['loss']:>10.4f}")
    print("=" * 55)

    winner_acc = "CNN V2" if metrics_v2["accuracy"] > metrics_v1["accuracy"] else "CNN V1"
    winner_loss = "CNN V2" if metrics_v2["loss"] < metrics_v1["loss"] else "CNN V1"
    print(f"  ✓ Best Accuracy:  {winner_acc}")
    print(f"  ✓ Lowest Loss:    {winner_loss}")
    print("=" * 55 + "\n")


def main() -> None:
    """
    Main evaluation pipeline:
        1. Load MNIST test data
        2. Load both trained models
        3. Evaluate each model
        4. Generate comparison charts
        5. Print summary table
    """
    logger.info("Starting model evaluation pipeline...")
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dirs = setup_output_dirs(base_path=project_root)

    # ── Load test data ─────────────────────────────────────────────────────────
    _, (x_test, y_test) = load_and_preprocess_mnist()
    logger.info(f"Test set loaded — Shape: {x_test.shape}")

    # ── Load models ───────────────────────────────────────────────────────────
    v1_path = os.path.join(project_root, "models", "cnn_v1.keras")
    v2_path = os.path.join(project_root, "models", "cnn_v2.keras")

    if not os.path.exists(v1_path):
        logger.error(f"CNN V1 model not found: {v1_path}")
        logger.error("Run `python training/train_v1.py` first.")
        sys.exit(1)

    if not os.path.exists(v2_path):
        logger.error(f"CNN V2 model not found: {v2_path}")
        logger.error("Run `python training/train_v2.py` first.")
        sys.exit(1)

    model_v1 = load_model(v1_path)
    model_v2 = load_model(v2_path)

    # ── Evaluate both models ───────────────────────────────────────────────────
    metrics_v1 = evaluate_model(model_v1, x_test, y_test, "CNN V1", dirs)
    metrics_v2 = evaluate_model(model_v2, x_test, y_test, "CNN V2", dirs)

    # ── Side-by-side comparison chart ─────────────────────────────────────────
    comparison_path = os.path.join(dirs["plots"], "model_comparison.png")
    compare_models(metrics_v1, metrics_v2, save_path=comparison_path)

    # ── Summary table ─────────────────────────────────────────────────────────
    print_summary_table(metrics_v1, metrics_v2)

    logger.info("Evaluation complete. All plots saved to plots/ directory.")


if __name__ == "__main__":
    main()
