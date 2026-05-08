"""Evaluation metrics for binary classification.

This module provides evaluation utilities for binary classification models.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _positive_class_scores(model: Any, X_test: Any) -> np.ndarray:
    """Extract positive class scores from a model.

    Handles various model types by checking for predict_proba,
    decision_function, or falling back to predict.
    """
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X_test))
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test))
        if scores.ndim > 1:
            scores = scores[:, 0]
        return scores

    return np.asarray(model.predict(X_test))


def _precision_at_top_fraction(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fraction: float,
) -> float:
    """Compute precision at top K% of predictions by score.

    Args:
        y_true: True labels
        y_score: Prediction scores
        fraction: Fraction of top predictions to consider

    Returns:
        Precision at top fraction
    """
    if fraction <= 0:
        return float("nan")

    n = int(max(1, round(len(y_true) * float(fraction))))
    order = np.argsort(-y_score, kind="stable")
    top = order[:n]

    if top.size == 0:
        return float("nan")

    return float(np.mean(y_true[top] == 1))


def evaluate_binary_classifier(
    model: Any,
    X_test: Any,
    y_test: Any,
) -> dict[str, float]:
    """Evaluate a binary classifier.

    Computes standard metrics:
    - Precision
    - Recall
    - F1 score
    - ROC-AUC
    - PR-AUC
    - Precision@Top5%
    - Precision@Top10%

    Args:
        model: Trained model with predict/predict_proba methods
        X_test: Test features
        y_test: True test labels

    Returns:
        Dictionary of metric_name -> value
    """
    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(X_test))
    y_score = _positive_class_scores(model, X_test)

    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "precision_at_top5pct": float("nan"),
        "precision_at_top10pct": float("nan"),
    }

    if len(np.unique(y_true)) >= 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["roc_auc"] = float("nan")

        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        except ValueError:
            metrics["pr_auc"] = float("nan")

        metrics["precision_at_top5pct"] = _precision_at_top_fraction(y_true, y_score, 0.05)
        metrics["precision_at_top10pct"] = _precision_at_top_fraction(y_true, y_score, 0.10)

    return metrics


def metrics_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a metrics DataFrame from a list of metric dictionaries.

    Args:
        rows: List of dicts, each containing model metrics

    Returns:
        DataFrame with metrics, sorted by model_id
    """
    frame = pd.DataFrame(rows)
    if "model_id" in frame.columns:
        frame = frame.sort_values("model_id", kind="stable").reset_index(drop=True)
    return frame


def get_y_score(model: Any, X_test: Any) -> np.ndarray:
    """Get prediction scores for positive class.

    Args:
        model: Trained model
        X_test: Test features

    Returns:
        Array of prediction scores for positive class
    """
    return _positive_class_scores(model, X_test)


def get_y_pred(model: Any, X_test: Any) -> np.ndarray:
    """Get binary predictions.

    Args:
        model: Trained model
        X_test: Test features

    Returns:
        Array of binary predictions
    """
    return np.asarray(model.predict(X_test))


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, title: str = "ROC Curve") -> Any:
    """Plot ROC curve.

    Args:
        y_true: True labels
        y_score: Prediction scores
        title: Plot title

    Returns:
        matplotlib Figure object
    """
    import matplotlib.pyplot as plt
    _setup_chinese_font()
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_pr_curve(y_true: np.ndarray, y_score: np.ndarray, title: str = "Precision-Recall Curve") -> Any:
    """Plot Precision-Recall curve.

    Args:
        y_true: True labels
        y_score: Prediction scores
        title: Plot title

    Returns:
        matplotlib Figure object
    """
    import matplotlib.pyplot as plt
    _setup_chinese_font()
    from sklearn.metrics import precision_recall_curve, average_precision_score

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color="darkorange", lw=2, label=f"PR curve (AP = {pr_auc:.4f})")

    baseline = y_true.mean() if y_true.sum() > 0 else 0
    ax.axhline(y=baseline, color="navy", lw=2, linestyle="--", label=f"Baseline ({baseline:.4f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str = "Confusion Matrix") -> Any:
    """Plot confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        title: Plot title

    Returns:
        matplotlib Figure object
    """
    import matplotlib.pyplot as plt
    _setup_chinese_font()
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Hot", "Hot"], yticklabels=["Not Hot", "Hot"])
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14)

    plt.tight_layout()
    return fig


def _setup_chinese_font():
    """Setup matplotlib for Chinese font support."""
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def plot_feature_importance(model: Any, feature_names: list[str] | None = None, title: str = "Feature Importance", top_n: int = 20) -> Any | None:
    """Plot feature importance for tree-based models.

    Args:
        model: Trained model (XGBoost, LightGBM, etc.)
        feature_names: List of feature names
        title: Plot title
        top_n: Number of top features to show

    Returns:
        matplotlib Figure object or None if not supported
    """
    import matplotlib.pyplot as plt
    _setup_chinese_font()

    importance = None

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "model") and hasattr(model.model, "feature_importances_"):
        importance = model.model.feature_importances_
    else:
        return None

    if importance is None or len(importance) == 0:
        return None

    names = feature_names if feature_names else [f"Feature {i}" for i in range(len(importance))]

    def truncate_name(name: str, max_len: int = 25) -> str:
        if len(name) <= max_len:
            return name
        return name[:max_len - 3] + "..."

    indices = np.argsort(importance)[::-1][:top_n]
    top_importance = importance[indices]
    top_names = [truncate_name(names[i]) for i in indices]

    fig_height = max(6, len(top_importance) * 0.4)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    bars = ax.barh(range(len(top_importance)), top_importance[::-1], color="steelblue")

    for i, bar in enumerate(bars):
        width = bar.get_width()
        if width > 0:
            ax.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                   f'{width:.4f}', va='center', fontsize=8)

    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0, max(top_importance) * 1.15)

    plt.tight_layout()
    return fig


__all__ = [
    "evaluate_binary_classifier",
    "metrics_frame",
    "get_y_score",
    "get_y_pred",
    "plot_roc_curve",
    "plot_pr_curve",
    "plot_confusion_matrix",
    "plot_feature_importance",
]
