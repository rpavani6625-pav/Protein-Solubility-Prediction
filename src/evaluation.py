"""Model evaluation metrics, calibration diagnostics, and visualization generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import GRAPHS_DIR, REPORTS_DIR, VALID_LABELS, ensure_directories


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute standard binary classification and probability calibration metrics."""
    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report_text": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[VALID_LABELS[0], VALID_LABELS[1]],
            digits=4,
            zero_division=0,
        ),
    }

    if y_prob is not None:
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        except ValueError:
            metrics["roc_auc"] = None
        try:
            metrics["brier_score"] = round(float(brier_score_loss(y_true, y_prob)), 4)
        except ValueError:
            metrics["brier_score"] = None
    else:
        metrics["roc_auc"] = None
        metrics["brier_score"] = None

    return metrics


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    output_path: Path,
    title: str = "Test Set Confusion Matrix",
) -> Path:
    """Render and save a clear confusion matrix figure."""
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = [f"Insoluble (0)", f"Soluble (1)"]
    ax.set(
        xticks=np.arange(cm_arr.shape[1]),
        yticks=np.arange(cm_arr.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title=title,
    )

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0
    total = cm_arr.sum() if cm_arr.sum() > 0 else 1
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = int(cm_arr[i, j])
            pct = 100.0 * count / total
            ax.text(
                j,
                i,
                f"{count:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if count > thresh else "#1f2937",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    title: str = "Receiver Operating Characteristic (ROC) Curve",
) -> Path:
    """Render and save ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    ax.plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"Calibrated SVM (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#9ca3af", lw=1.4, linestyle="--", label="Random Baseline (AUC = 0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    title: str = "Precision-Recall Curve",
) -> Path:
    """Render and save Precision-Recall curve with PR-AUC."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall_vals, precision_vals)
    baseline = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    ax.plot(
        recall_vals,
        precision_vals,
        color="#059669",
        lw=2.2,
        label=f"Calibrated SVM (PR-AUC = {pr_auc:.4f})",
    )
    ax.axhline(baseline, color="#9ca3af", lw=1.4, linestyle="--", label=f"Positive Prevalence ({baseline:.2f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    title: str = "Probability Calibration Curve (Reliability Diagram)",
) -> Path:
    """Render and save reliability curve comparing predicted probabilities vs actual solubility."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    brier = brier_score_loss(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    ax.plot(
        prob_pred,
        prob_true,
        marker="o",
        lw=2.2,
        color="#7c3aed",
        label=f"Calibrated SVM (Brier = {brier:.4f})",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", lw=1.4, label="Perfect Calibration")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel("Mean Predicted Solubility Probability")
    ax.set_ylabel("Observed Fraction of Soluble Proteins")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_dataset_class_distribution(
    dataset_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render class distribution bar chart across train, valid, and test splits."""
    splits = ["train", "valid", "test"]
    labels = ["Training", "Validation", "Testing"]
    soluble = [dataset_summary["splits"][s]["soluble_count"] for s in splits]
    insoluble = [dataset_summary["splits"][s]["insoluble_count"] for s in splits]

    x = np.arange(len(splits))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    bars1 = ax.bar(x - width / 2, insoluble, width, label="Insoluble (0)", color="#ef4444", alpha=0.88)
    bars2 = ax.bar(x + width / 2, soluble, width, label="Soluble (1)", color="#10b981", alpha=0.88)

    ax.set_ylabel("Number of Proteins")
    ax.set_title("Class Distribution Across Dataset Splits")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_evaluation_artifacts(
    evaluation_payload: dict[str, Any],
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    y_test_prob: np.ndarray | None,
    dataset_summary: dict[str, Any] | None = None,
    graphs_dir: Path = GRAPHS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Path]:
    """Generate and persist all evaluation plots and JSON/text reports."""
    ensure_directories()
    graphs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    cm_path = graphs_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        evaluation_payload["test_metrics"]["confusion_matrix"],
        cm_path,
        title="Test Set Confusion Matrix (Calibrated SVM + ESM-2)",
    )
    saved_paths["confusion_matrix"] = cm_path

    if y_test_prob is not None:
        roc_path = graphs_dir / "roc_curve.png"
        plot_roc_curve(y_test, y_test_prob, roc_path)
        saved_paths["roc_curve"] = roc_path

        pr_path = graphs_dir / "precision_recall_curve.png"
        plot_precision_recall_curve(y_test, y_test_prob, pr_path)
        saved_paths["precision_recall_curve"] = pr_path

        cal_path = graphs_dir / "calibration_curve.png"
        plot_calibration_curve(y_test, y_test_prob, cal_path)
        saved_paths["calibration_curve"] = cal_path

    if dataset_summary is not None and "splits" in dataset_summary:
        dist_path = graphs_dir / "class_distribution.png"
        plot_dataset_class_distribution(dataset_summary, dist_path)
        saved_paths["class_distribution"] = dist_path

    metrics_json_path = reports_dir / "evaluation_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)
    saved_paths["metrics_json"] = metrics_json_path

    # Human-readable text summary
    vm = evaluation_payload["validation_metrics"]
    tm = evaluation_payload["test_metrics"]
    lines = [
        "============================================================",
        "PROTEIN SOLUBILITY PREDICTION - MODEL EVALUATION REPORT",
        "============================================================",
        f"Selected Model Variant : {evaluation_payload['selected_model_description']}",
        f"Calibration Method     : {evaluation_payload['calibration_method']}",
        f"ESM-2 Feature Model    : {evaluation_payload['feature_config']['model_name']}",
        f"Embedding Dimension    : {evaluation_payload['feature_config']['embedding_dim']}",
        f"Long Sequence Strategy : {evaluation_payload['feature_config']['long_seq_strategy']}",
        "",
        "--- VALIDATION SET METRICS (Model Selection) ---",
        f"  Samples   : {vm['n_samples']:,}",
        f"  Accuracy  : {vm['accuracy']:.4f}",
        f"  Precision : {vm['precision']:.4f}",
        f"  Recall    : {vm['recall']:.4f}",
        f"  F1-score  : {vm['f1_score']:.4f}",
        f"  ROC-AUC   : {vm['roc_auc']}",
        f"  Brier     : {vm['brier_score']}",
        "",
        "--- TEST SET METRICS (Untouched Final Evaluation) ---",
        f"  Samples   : {tm['n_samples']:,}",
        f"  Accuracy  : {tm['accuracy']:.4f}",
        f"  Precision : {tm['precision']:.4f}",
        f"  Recall    : {tm['recall']:.4f}",
        f"  F1-score  : {tm['f1_score']:.4f}",
        f"  ROC-AUC   : {tm['roc_auc']}",
        f"  Brier     : {tm['brier_score']}",
        "",
        "Test Set Classification Report:",
        tm["classification_report_text"],
        "Note on Calibration:",
        "  Predicted probabilities are calibrated using Platt scaling (sigmoid calibration)",
        "  via cross-validation. A high confidence score reflects statistical agreement with",
        "  training patterns and is NOT a guarantee of biological or experimental correctness.",
    ]

    report_txt_path = reports_dir / "evaluation_report.txt"
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    saved_paths["report_txt"] = report_txt_path

    return saved_paths
