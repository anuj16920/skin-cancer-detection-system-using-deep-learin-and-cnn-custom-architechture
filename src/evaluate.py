"""
evaluate.py
-----------
Post-training evaluation: confusion matrix, classification report,
ROC curve, and training history plots.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    ConfusionMatrixDisplay,
)


# ─────────────────────────────────────────────
# Prediction helper
# ─────────────────────────────────────────────
def get_predictions(model, test_ds, threshold: float = 0.5):
    """
    Run inference on the test dataset.

    Returns:
        y_true  : 1-D array of ground-truth labels
        y_pred  : 1-D array of predicted labels (after threshold)
        y_proba : 1-D array of predicted probabilities
    """
    y_proba_list, y_true_list = [], []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_proba_list.append(probs.squeeze())
        y_true_list.append(labels.numpy())

    y_proba = np.concatenate(y_proba_list)
    y_true  = np.concatenate(y_true_list)
    y_pred  = (y_proba >= threshold).astype(int)

    return y_true, y_pred, y_proba


# ─────────────────────────────────────────────
# Plot: Confusion Matrix
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Evaluate] Confusion matrix saved → {save_path}")


# ─────────────────────────────────────────────
# Plot: ROC Curve
# ─────────────────────────────────────────────
def plot_roc_curve(y_true, y_proba, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#E63946", lw=2,
            label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Receiver Operating Characteristic", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Evaluate] ROC curve saved → {save_path}")
    return roc_auc


# ─────────────────────────────────────────────
# Plot: Training History
# ─────────────────────────────────────────────
def plot_training_history(history, save_path):
    """Plot accuracy, loss, F1, and AUC vs. epoch."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    # Determine which metrics are available
    has_f1  = "f1_score"  in hist
    has_auc = "auc"       in hist

    n_cols  = 2
    n_rows  = 2 if (has_f1 or has_auc) else 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 5 * n_rows))
    axes = np.array(axes).reshape(n_rows, n_cols)

    # ── Accuracy ────────────────────────────
    ax = axes[0, 0]
    ax.plot(epochs, hist["accuracy"],     label="Train Acc",  color="#2176AE")
    ax.plot(epochs, hist["val_accuracy"], label="Val Acc",    color="#F4A261", linestyle="--")
    ax.set_title("Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(alpha=0.3)

    # ── Loss ────────────────────────────────
    ax = axes[0, 1]
    ax.plot(epochs, hist["loss"],     label="Train Loss", color="#E63946")
    ax.plot(epochs, hist["val_loss"], label="Val Loss",   color="#2A9D8F", linestyle="--")
    ax.set_title("Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)

    if n_rows == 2:
        # ── F1 Score ────────────────────────
        ax = axes[1, 0]
        if has_f1:
            ax.plot(epochs, hist["f1_score"],     label="Train F1", color="#2176AE")
            ax.plot(epochs, hist["val_f1_score"], label="Val F1",   color="#F4A261", linestyle="--")
            ax.set_title("F1 Score", fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel("F1")
            ax.legend(); ax.grid(alpha=0.3)
        else:
            ax.axis("off")

        # ── AUC ─────────────────────────────
        ax = axes[1, 1]
        if has_auc:
            ax.plot(epochs, hist["auc"],     label="Train AUC", color="#E63946")
            ax.plot(epochs, hist["val_auc"], label="Val AUC",   color="#2A9D8F", linestyle="--")
            ax.set_title("AUC", fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel("AUC")
            ax.legend(); ax.grid(alpha=0.3)
        else:
            ax.axis("off")

    fig.suptitle("Training History", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Training history plot saved → {save_path}")


# ─────────────────────────────────────────────
# Master evaluation function
# ─────────────────────────────────────────────
def run_evaluation(
    model,
    test_ds,
    test_labels,
    history,
    output_dir:   str,
    class_names:  list = None,
    threshold:    float = 0.5,
):
    """
    Run full evaluation pipeline and save results to output_dir.

    Args:
        model       : trained Keras model
        test_ds     : tf.data.Dataset (test split)
        test_labels : ground-truth numpy array
        history     : Keras History object from model.fit
        output_dir  : directory to save all plots
        class_names : list of class label strings
        threshold   : classification threshold
    """
    if class_names is None:
        class_names = ["Benign", "Malignant"]

    os.makedirs(output_dir, exist_ok=True)

    # ── Predictions ─────────────────────────
    print("\n[Evaluate] Running predictions on test set ...")
    y_true, y_pred, y_proba = get_predictions(model, test_ds, threshold)

    # ── Classification Report ────────────────
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    report = classification_report(y_true, y_pred,
                                   target_names=class_names, digits=4)
    print(report)

    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("CLASSIFICATION REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(report)
    print(f"[Evaluate] Classification report saved → {report_path}")

    # ── Plots ───────────────────────────────
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=os.path.join(output_dir, "confusion_matrix.png"),
    )

    roc_auc = plot_roc_curve(
        y_true, y_proba,
        save_path=os.path.join(output_dir, "roc_curve.png"),
    )
    print(f"[Evaluate] Test AUC: {roc_auc:.4f}")

    plot_training_history(
        history,
        save_path=os.path.join(output_dir, "training_history.png"),
    )

    # ── Summary ─────────────────────────────
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)

    print("\n" + "=" * 60)
    print("TEST SET SUMMARY")
    print("=" * 60)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  AUC       : {roc_auc:.4f}")
    print("=" * 60)

    # Save numeric summary
    summary_path = os.path.join(output_dir, "test_summary.txt")
    with open(summary_path, "w") as f:
        f.write("TEST SET SUMMARY\n")
        f.write("=" * 60 + "\n")
        f.write(f"Accuracy  : {acc:.4f}\n")
        f.write(f"Precision : {prec:.4f}\n")
        f.write(f"Recall    : {rec:.4f}\n")
        f.write(f"F1 Score  : {f1:.4f}\n")
        f.write(f"AUC       : {roc_auc:.4f}\n")
    print(f"[Evaluate] Summary saved → {summary_path}")
