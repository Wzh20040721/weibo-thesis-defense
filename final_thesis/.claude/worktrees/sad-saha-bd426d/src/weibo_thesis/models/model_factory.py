"""Model factory for creating models from configuration.

This module provides a factory pattern for creating models:
- LogisticRegression
- XGBoost
- LightGBM
- CatBoost
- RandomForest

Supports:
- Binary classification
- Multiclass classification (future)
- Regression (future)
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# Import ModelConfig from config module
from ..config.loader import ModelConfig


class BinaryClassificationModel(ABC):
    """Abstract base class for binary classification models."""

    @abstractmethod
    def fit(self, X, y, **kwargs):
        """Fit the model."""
        pass

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        pass

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        pass


def _get_n_jobs() -> int:
    """Get optimal number of jobs for model training."""
    cpu_count = os.cpu_count() or 1
    return max(1, min(8, cpu_count // 2))


def _compute_scale_pos_weight(y) -> float:
    """Compute scale_pos_weight for imbalanced data."""
    labels = np.asarray(y)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives <= 0 or negatives <= 0:
        return 1.0
    return float(negatives / positives)


class XGBoostWrapper(BinaryClassificationModel):
    """XGBoost binary classifier wrapper."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self._best_iteration = None

    def fit(self, X, y, sample_weight=None, eval_set=None, **kwargs):
        """Fit XGBoost model."""
        y = np.asarray(y)

        scale_pos_weight = self.config.scale_pos_weight
        if scale_pos_weight is None:
            scale_pos_weight = _compute_scale_pos_weight(y)

        params = {
            "n_estimators": self.config.n_estimators,
            "max_depth": self.config.max_depth,
            "learning_rate": self.config.learning_rate,
            "subsample": self.config.subsample,
            "colsample_bytree": self.config.colsample_bytree,
            "min_child_weight": self.config.min_child_weight,
            "gamma": self.config.gamma,
            "reg_alpha": self.config.reg_alpha,
            "reg_lambda": self.config.reg_lambda,
            "scale_pos_weight": scale_pos_weight,
            "random_state": self.config.random_state,
            "n_jobs": _get_n_jobs(),
            "eval_metric": "logloss",
            "tree_method": "hist",
        }

        self.model = XGBClassifier(**params)

        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)
        if eval_set is not None:
            fit_kwargs["eval_set"] = eval_set
            fit_kwargs["verbose"] = False
            try:
                self.model.fit(X, y, early_stopping_rounds=self.config.early_stopping_rounds, **fit_kwargs)
                self._best_iteration = getattr(self.model, "best_iteration", None)
                return self
            except TypeError:
                self.model.set_params(early_stopping_rounds=self.config.early_stopping_rounds)

        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class LogisticRegressionWrapper(BinaryClassificationModel):
    """Logistic regression wrapper."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None

    def fit(self, X, y, **kwargs):
        """Fit logistic regression model."""
        y = np.asarray(y)

        class_weight = self.config.class_weight
        if class_weight == "balanced" and isinstance(class_weight, str):
            class_weight = "balanced"

        self.model = LogisticRegression(
            max_iter=self.config.max_iter,
            solver=self.config.solver,
            class_weight=class_weight,
            random_state=self.config.random_state,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class LightGBMWrapper(BinaryClassificationModel):
    """LightGBM binary classifier wrapper."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None

    def fit(self, X, y, **kwargs):
        """Fit LightGBM model."""
        y = np.asarray(y)

        scale_pos_weight = self.config.scale_pos_weight
        if scale_pos_weight is None:
            scale_pos_weight = _compute_scale_pos_weight(y)

        class_weight = self.config.class_weight
        if class_weight == "balanced":
            class_weight = "balanced"

        self.model = LGBMClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            min_child_weight=self.config.min_child_weight,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
            scale_pos_weight=scale_pos_weight,
            class_weight=class_weight,
            random_state=self.config.random_state,
            n_jobs=_get_n_jobs(),
            objective="binary",
        )
        self.model.fit(X, np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class RandomForestWrapper(BinaryClassificationModel):
    """Random Forest wrapper."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None

    def fit(self, X, y, **kwargs):
        """Fit Random Forest model."""
        y = np.asarray(y)

        class_weight = self.config.class_weight
        if class_weight == "balanced":
            class_weight = "balanced_subsample"

        self.model = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_leaf=self.config.min_child_weight,
            class_weight=class_weight,
            random_state=self.config.random_state,
            n_jobs=_get_n_jobs(),
        )
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class ModelFactory:
    """Factory for creating model instances."""

    _model_classes = {
        "xgboost": XGBoostWrapper,
        "logistic_regression": LogisticRegressionWrapper,
        "lightgbm": LightGBMWrapper,
        "random_forest": RandomForestWrapper,
    }

    @classmethod
    def register_model(cls, name: str, model_class: type[BinaryClassificationModel]) -> None:
        """Register a new model class."""
        cls._model_classes[name] = model_class

    @classmethod
    def create(cls, config: ModelConfig | dict[str, Any]) -> BinaryClassificationModel:
        """Create a model instance from config.

        Args:
            config: ModelConfig or dict with model parameters

        Returns:
            Model instance
        """
        if isinstance(config, dict):
            config = ModelConfig(**config)

        model_class = cls._model_classes.get(config.name)
        if model_class is None:
            raise ValueError(
                f"Unknown model: {config.name}\n"
                f"Available models: {list(cls._model_classes.keys())}"
            )

        return model_class(config)

    @classmethod
    def get_available_models(cls) -> list[str]:
        """Get list of available model names."""
        return list(cls._model_classes.keys())


def create_model(
    name: str = "xgboost",
    task_type: str = "binary",
    **kwargs,
) -> BinaryClassificationModel:
    """Convenience function to create a model.

    Args:
        name: Model name
        task_type: Task type (binary, multiclass, regression)
        **kwargs: Additional model parameters

    Returns:
        Model instance
    """
    config = ModelConfig(name=name, task_type=task_type, **kwargs)
    return ModelFactory.create(config)


def get_available_models() -> list[str]:
    """Get list of available model names."""
    return ModelFactory.get_available_models()
