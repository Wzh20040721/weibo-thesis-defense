"""Model training utilities.

This module provides training and prediction utilities.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from .model_factory import BinaryClassificationModel


def train_model(
    model: BinaryClassificationModel,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    **fit_kwargs,
) -> BinaryClassificationModel:
    """Train a model with optional validation set for early stopping.

    Args:
        model: Model instance
        X_train: Training features
        y_train: Training labels
        X_val: Optional validation features
        y_val: Optional validation labels
        **fit_kwargs: Additional fit parameters

    Returns:
        Trained model
    """
    eval_set = None
    if X_val is not None and y_val is not None:
        eval_set = [(X_val, y_val)]

    model.fit(X_train, y_train, eval_set=eval_set, **fit_kwargs)
    return model


def predict(
    model: BinaryClassificationModel,
    X,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict labels and probabilities.

    Args:
        model: Trained model
        X: Features

    Returns:
        Tuple of (predictions, probabilities)
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    return y_pred, y_proba


def compute_metrics(
    y_true,
    y_pred,
    y_proba,
) -> dict[str, float]:
    """Compute classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
        average_precision_score,
    )

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if len(np.unique(y_true)) >= 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
        metrics["pr_auc"] = average_precision_score(y_true, y_proba[:, 1])

    return metrics


def _positive_class_scores(model: Any, X_test: Any) -> np.ndarray:
    """Get positive class scores from a model."""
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
