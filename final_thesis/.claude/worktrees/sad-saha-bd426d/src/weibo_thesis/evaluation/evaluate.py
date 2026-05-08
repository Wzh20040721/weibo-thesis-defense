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


__all__ = [
    "evaluate_binary_classifier",
    "metrics_frame",
]
