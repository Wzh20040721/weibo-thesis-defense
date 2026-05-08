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
        threshold = getattr(self.config, "prediction_threshold", 0.5)
        if threshold != 0.5:
            proba = self.predict_proba(X)
            return (proba[:, 1] >= threshold).astype(int)
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class XGBoostHardNegativeWrapper(XGBoostWrapper):
    """XGBoost with a second weighted fit for hard negative samples."""

    def fit(self, X, y, sample_weight=None, eval_set=None, **kwargs):
        y = np.asarray(y)

        # First fit: identify negatives that the base model scores too high.
        super().fit(X, y, sample_weight=sample_weight, eval_set=eval_set, **kwargs)
        scores = self.predict_proba(X)[:, 1]
        hard_threshold = getattr(self.config, "hard_negative_threshold", 0.6)
        hard_weight = getattr(self.config, "hard_negative_weight", 1.8)
        hard_negatives = (y == 0) & (scores >= hard_threshold)

        weights = np.ones(len(y), dtype=float)
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float).copy()
        weights[hard_negatives] *= hard_weight

        # Second fit: reuse the normal XGBoost path with adjusted weights.
        return super().fit(X, y, sample_weight=weights, eval_set=eval_set, **kwargs)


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


class CatBoostWrapper(BinaryClassificationModel):
    """CatBoost binary classifier wrapper."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None

    def fit(self, X, y, **kwargs):
        """Fit CatBoost model."""
        from catboost import CatBoostClassifier

        y = np.asarray(y)

        scale_pos_weight = self.config.scale_pos_weight
        if scale_pos_weight is None:
            scale_pos_weight = _compute_scale_pos_weight(y)

        iterations = getattr(self.config, 'catboost_iterations', 300)
        depth = getattr(self.config, 'catboost_depth', 6)
        learning_rate = getattr(self.config, 'catboost_learning_rate', 0.05)

        self.model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale_pos_weight,
            random_seed=self.config.random_state,
            verbose=False,
            thread_count=_get_n_jobs(),
        )
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class TwoStageClassifierWrapper(BinaryClassificationModel):
    """Two-stage classifier for high recall.

    Stage 1: Train XGBoost with low threshold to achieve target recall.
    Stage 2: Train XGBoost on uncertain samples for precision improvement.

    Configurable parameters:
    - target_recall: Target recall for Stage 1 (default: 0.98)
    - uncertain_lower_ratio: Lower bound ratio for uncertain interval (default: 0.5)
    - uncertain_upper_ratio: Upper bound ratio for uncertain interval (default: 1.5)
    - stage2_min_samples: Minimum samples needed to train Stage 2 (default: 10)
    - stage2_n_estimators: Stage 2 n_estimators (default: stage1 / 2)
    - stage2_max_depth: Stage 2 max_depth (default: stage1 - 1)
    - stage2_learning_rate: Stage 2 learning_rate (default: stage1 * 1.5)
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.stage1_model = None
        self.stage2_model = None
        self.stage1_threshold = 0.5
        self.target_recall = getattr(config, 'target_recall', 0.98)
        self.uncertain_lower_ratio = getattr(config, 'uncertain_lower_ratio', 0.5)
        self.uncertain_upper_ratio = getattr(config, 'uncertain_upper_ratio', 1.5)
        self.stage2_min_samples = getattr(config, 'stage2_min_samples', 10)

    def fit(self, X, y, **kwargs):
        """Fit two-stage model."""
        from xgboost import XGBClassifier

        y = np.asarray(y)
        scale_pos_weight = _compute_scale_pos_weight(y)

        n_estimators = self.config.stage1_n_estimators
        max_depth = self.config.stage1_max_depth
        learning_rate = self.config.stage1_learning_rate
        subsample = self.config.subsample
        colsample_bytree = self.config.colsample_bytree

        self.stage1_model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            scale_pos_weight=scale_pos_weight,
            random_state=self.config.random_state,
            n_jobs=_get_n_jobs(),
            eval_metric="logloss",
            tree_method="hist",
        )
        self.stage1_model.fit(X, y)

        proba = self.stage1_model.predict_proba(X)[:, 1]
        self.stage1_threshold = self._find_threshold(proba, y, self.target_recall)

        uncertain_mask = self._get_uncertain_mask(proba)
        n_uncertain = uncertain_mask.sum()
        n_positive_in_uncertain = (uncertain_mask & (y == 1)).sum()

        stage2_n_estimators = getattr(self.config, 'stage2_n_estimators', n_estimators // 2)
        stage2_max_depth = getattr(self.config, 'stage2_max_depth', max(2, max_depth - 1))
        stage2_learning_rate = getattr(self.config, 'stage2_learning_rate', learning_rate * 1.5)

        if n_uncertain >= self.stage2_min_samples and n_positive_in_uncertain > 0:
            X_uncertain = X[uncertain_mask]
            y_uncertain = y[uncertain_mask]
            self.stage2_model = XGBClassifier(
                n_estimators=stage2_n_estimators,
                max_depth=stage2_max_depth,
                learning_rate=stage2_learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                scale_pos_weight=scale_pos_weight,
                random_state=self.config.random_state,
                n_jobs=_get_n_jobs(),
            )
            self.stage2_model.fit(X_uncertain, y_uncertain)
        else:
            self.stage2_model = None

        return self

    def _get_uncertain_mask(self, proba):
        """Get mask for uncertain samples."""
        lower_bound = self.stage1_threshold * self.uncertain_lower_ratio
        upper_bound = self.stage1_threshold * self.uncertain_upper_ratio
        return (proba > lower_bound) & (proba < upper_bound)

    def _find_threshold(self, proba, y_true, target_recall):
        """Find threshold to achieve target recall."""
        y_true = np.asarray(y_true)
        thresholds = np.linspace(0.01, 0.99, 99)
        best_threshold = None
        best_recall = -1.0

        for thresh in thresholds:
            pred = (proba >= thresh).astype(int)
            tp = ((pred == 1) & (y_true == 1)).sum()
            recall = tp / max(1, (y_true == 1).sum())
            if recall > best_recall:
                best_recall = recall
                best_threshold = thresh
            if pred.sum() > 0 and recall >= target_recall:
                # Keep scanning upward; the highest threshold that preserves the
                # target recall gives the best chance of controlling false positives.
                best_threshold = thresh

        return float(best_threshold if best_threshold is not None else 0.3)

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        if self.stage2_model is not None:
            stage1_proba = self.stage1_model.predict_proba(X)[:, 1]
            uncertain_mask = self._get_uncertain_mask(stage1_proba)
            pred = np.zeros(X.shape[0], dtype=int)
            pred[~uncertain_mask] = (stage1_proba[~uncertain_mask] >= self.stage1_threshold).astype(int)
            if uncertain_mask.sum() > 0:
                pred[uncertain_mask] = self.stage2_model.predict(X[uncertain_mask])
            return pred
        else:
            proba = self.stage1_model.predict_proba(X)[:, 1]
            return (proba >= self.stage1_threshold).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        if self.stage2_model is not None:
            stage1_proba = self.stage1_model.predict_proba(X)[:, 1]
            uncertain_mask = self._get_uncertain_mask(stage1_proba)
            proba = stage1_proba.copy()
            if uncertain_mask.sum() > 0:
                proba[uncertain_mask] = self.stage2_model.predict_proba(X[uncertain_mask])[:, 1]
            return np.column_stack([1 - proba, proba])
        else:
            return self.stage1_model.predict_proba(X)


class StackingClassifierWrapper(BinaryClassificationModel):
    """Stacking ensemble classifier.

    Combines predictions from multiple base models using a meta-learner.
    Base models are specified in config.base_models.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.base_models = []
        self.meta_model = None
        self.base_names = getattr(config, 'base_models', ['xgboost', 'catboost', 'lightgbm'])

    def _get_base_model_configs(self, y):
        """Get base model configurations based on base_models config."""
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
        from lightgbm import LGBMClassifier

        model_map = {
            'xgboost': {
                'model_class': XGBClassifier,
                'params': {
                    'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.06,
                    'subsample': 0.9, 'colsample_bytree': 0.9,
                    'scale_pos_weight': _compute_scale_pos_weight(y),
                    'random_state': self.config.random_state, 'n_jobs': _get_n_jobs(),
                    'eval_metric': 'logloss', 'tree_method': 'hist'
                }
            },
            'catboost': {
                'model_class': CatBoostClassifier,
                'params': {
                    'iterations': 200, 'depth': 5, 'learning_rate': 0.05,
                    'scale_pos_weight': _compute_scale_pos_weight(y),
                    'random_seed': self.config.random_state,
                    'verbose': False, 'thread_count': _get_n_jobs()
                }
            },
            'lightgbm': {
                'model_class': LGBMClassifier,
                'params': {
                    'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.06,
                    'subsample': 0.9, 'colsample_bytree': 0.9,
                    'scale_pos_weight': _compute_scale_pos_weight(y),
                    'random_state': self.config.random_state, 'n_jobs': _get_n_jobs()
                }
            },
            'C': {
                'model_class': XGBClassifier,
                'params': {
                    'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.06,
                    'subsample': 0.9, 'colsample_bytree': 0.9,
                    'scale_pos_weight': _compute_scale_pos_weight(y),
                    'random_state': self.config.random_state, 'n_jobs': _get_n_jobs(),
                    'eval_metric': 'logloss', 'tree_method': 'hist'
                }
            },
            'F': {
                'model_class': CatBoostClassifier,
                'params': {
                    'iterations': 200, 'depth': 5, 'learning_rate': 0.05,
                    'scale_pos_weight': _compute_scale_pos_weight(y),
                    'random_seed': self.config.random_state,
                    'verbose': False, 'thread_count': _get_n_jobs()
                }
            },
            'H': {
                'model_class': LGBMClassifier,
                'params': {
                    'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.06,
                    'subsample': 0.9, 'colsample_bytree': 0.9,
                    'scale_pos_weight': _compute_scale_pos_weight(y),
                    'random_state': self.config.random_state, 'n_jobs': _get_n_jobs()
                }
            },
        }

        configs = []
        for model_name in self.base_names:
            if model_name in model_map:
                cfg = model_map[model_name].copy()
                cfg['name'] = model_name
                configs.append(cfg)
            else:
                raise ValueError(f"Unknown base model: {model_name}")

        return configs

    def fit(self, X, y, **kwargs):
        """Fit stacking ensemble using meta-learner."""
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(y)

        base_configs = self._get_base_model_configs(y)

        self.base_models = []
        for cfg in base_configs:
            model = cfg["model_class"](**cfg["params"])
            model.fit(X, y)
            self.base_models.append(model)

        n_models = len(self.base_models)
        n_samples = X.shape[0]
        meta_features = np.zeros((n_samples, n_models))
        for i, model in enumerate(self.base_models):
            meta_features[:, i] = model.predict_proba(X)[:, 1]

        self.meta_model = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=self.config.random_state
        )
        self.meta_model.fit(meta_features, y)

        return self

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        meta_features = self._get_meta_features(X)
        return self.meta_model.predict(meta_features)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        meta_features = self._get_meta_features(X)
        return self.meta_model.predict_proba(meta_features)

    def _get_meta_features(self, X):
        """Get meta-features from base models."""
        n_models = len(self.base_models)
        n_samples = X.shape[0]
        meta_features = np.zeros((n_samples, n_models))
        for i, model in enumerate(self.base_models):
            meta_features[:, i] = model.predict_proba(X)[:, 1]
        return meta_features


class ModelFactory:
    """Factory for creating model instances."""

    _model_classes = {
        "xgboost": XGBoostWrapper,
        "xgboost_hard_negative": XGBoostHardNegativeWrapper,
        "logistic_regression": LogisticRegressionWrapper,
        "lightgbm": LightGBMWrapper,
        "random_forest": RandomForestWrapper,
        "catboost": CatBoostWrapper,
        "xgboost_two_stage": TwoStageClassifierWrapper,
        "stacking_ensemble": StackingClassifierWrapper,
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
