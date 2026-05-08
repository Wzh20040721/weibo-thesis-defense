"""Model Training for Original Models A-H.

This module re-implements the original train_model_suite() logic
to support all original models (A, B, C, D, E, F, G, H) in a
configuration-driven way.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from ..config.loader import ModelConfig


# ============================================================================
# Utility Functions
# ============================================================================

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


def _split_train_val(X, y, *, test_size: float = 0.2):
    """Split data for early stopping."""
    y_arr = np.asarray(y)
    indices = np.arange(len(y_arr))
    if len(indices) < 3:
        return indices, np.asarray([], dtype=int)

    classes, counts = np.unique(y_arr, return_counts=True)
    stratify = y_arr if len(classes) >= 2 and int(counts.min()) >= 2 else None

    if stratify is not None:
        required_val = int(len(classes))
        requested_val = max(1, int(round(float(test_size) * len(indices))))
        requested_val = max(requested_val, required_val)
        if requested_val >= len(indices):
            return indices, np.asarray([], dtype=int)
        test_size = float(requested_val) / float(len(indices))

    try:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=42,
            stratify=stratify,
        )
    except ValueError:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=42,
            stratify=None,
        )
    return train_idx, val_idx


def _fit_xgb_with_early_stopping(
    X,
    y,
    params: dict[str, Any],
    early_stopping_rounds: int = 25,
    sample_weight: np.ndarray | None = None,
) -> tuple[XGBClassifier, int]:
    """Fit XGBoost with early stopping."""
    y_arr = np.asarray(y)
    train_idx, val_idx = _split_train_val(X, y_arr, test_size=0.2)

    if val_idx.size == 0:
        estimator = XGBClassifier(
            random_state=42,
            n_jobs=_get_n_jobs(),
            eval_metric="logloss",
            tree_method="hist",
            **params,
        )
        if sample_weight is not None:
            estimator.fit(X, y_arr, sample_weight=np.asarray(sample_weight, dtype=float))
        else:
            estimator.fit(X, y_arr)
        return estimator, int(params.get("n_estimators", 1))

    X_train = X[train_idx]
    y_train = y_arr[train_idx]
    X_val = X[val_idx]
    y_val = y_arr[val_idx]

    estimator = XGBClassifier(
        random_state=42,
        n_jobs=_get_n_jobs(),
        eval_metric="logloss",
        tree_method="hist",
        **params,
    )

    fit_kwargs = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = np.asarray(sample_weight[train_idx], dtype=float)

    try:
        estimator.fit(X_train, y_train, early_stopping_rounds=early_stopping_rounds, **fit_kwargs)
    except TypeError:
        estimator.set_params(early_stopping_rounds=early_stopping_rounds)
        estimator.fit(X_train, y_train, **fit_kwargs)

    return estimator, int(getattr(estimator, "best_iteration", params.get("n_estimators", 1)))


def _fit(estimator, X, y, **kwargs):
    """Fit an estimator."""
    estimator.fit(X, np.asarray(y), **kwargs)
    return estimator


# ============================================================================
# Model Configurations for A-H
# ============================================================================

MODEL_CONFIGS = {
    "A": {
        "feature_set": "A",
        "model_type": "logistic_regression",
        "params": {
            "max_iter": 1000,
            "class_weight": "balanced",
            "solver": "liblinear",
        },
    },
    "B": {
        "feature_set": "A",
        "model_type": "xgboost",
        "params": {
            "n_estimators": 40,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
    },
    "C": {
        "feature_set": "AB",
        "model_type": "xgboost_c",  # Special: with prediction threshold
        "params": {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "max_delta_step": 0,
            "prediction_threshold": 0.47,
        },
    },
    "D": {
        "feature_set": "D",
        "model_type": "xgboost",
        "params": {
            "n_estimators": 250,
            "max_depth": 4,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
        },
    },
    "E": {
        "feature_set": "AB",
        "model_type": "xgboost_hard_negative",  # Special: hard negative mining
        "params": {
            "n_estimators": 250,
            "max_depth": 4,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "hard_negative_threshold": 0.6,
            "hard_negative_weight": 1.8,
        },
    },
    "F": {
        "feature_set": "PACK",
        "model_type": "catboost",
        "params": {
            "catboost_iterations": 300,
            "catboost_depth": 6,
            "catboost_learning_rate": 0.05,
        },
    },
    "G": {
        "feature_set": "PACK",
        "model_type": "stacking",
        "params": {
            "base_models": ["C", "F", "H"],
        },
    },
    "H": {
        "feature_set": "PACK",
        "model_type": "xgboost_two_stage",
        "params": {
            "n_estimators": 150,
            "max_depth": 4,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "target_recall": 0.98,
        },
    },
}


# ============================================================================
# Trained Model Container
# ============================================================================

@dataclass
class TrainedModel:
    """Container for a trained model."""
    model_id: str
    estimator: Any
    feature_set: str
    best_iteration: int | None = None
    prediction_threshold: float = 0.5

    def predict(self, X) -> np.ndarray:
        """Predict binary labels."""
        if hasattr(self, "prediction_threshold") and self.prediction_threshold != 0.5:
            proba = self.estimator.predict_proba(X)
            return (proba[:, 1] >= self.prediction_threshold).astype(int)
        return self.estimator.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        return self.estimator.predict_proba(X)


class StackingModel:
    """Stacking ensemble model that properly handles feature stacking during prediction."""

    def __init__(
        self,
        meta_learner: Any,
        base_models: dict[str, TrainedModel],
        model_id: str = "G",
        feature_set: str = "PACK",
    ):
        self.meta_learner = meta_learner
        self.base_models = base_models
        self.model_id = model_id
        self.feature_set = feature_set
        # For compatibility with TrainedModel interface
        self.estimator = meta_learner
        self._feature_sets = {
            "C": "AB",
            "F": "PACK",
            "H": "PACK",
        }

    def predict(self, X) -> np.ndarray:
        """Predict binary labels using stacked features."""
        X_stacked = self._stack_features(X)
        return self.meta_learner.predict(X_stacked)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities using stacked features."""
        X_stacked = self._stack_features(X)
        return self.meta_learner.predict_proba(X_stacked)

    def _stack_features(self, X) -> np.ndarray:
        """Create stacked features from base model predictions."""
        stacked_features = []
        for model_id in ["C", "F", "H"]:
            if model_id in self.base_models:
                try:
                    proba = self.base_models[model_id].predict_proba(X)
                    if proba is not None and len(proba.shape) == 2 and proba.shape[1] == 2:
                        stacked_features.append(proba)
                except Exception as e:
                    print(f"Warning: Model {model_id} predict_proba failed during prediction: {type(e).__name__}: {e}")
        if not stacked_features:
            raise ValueError("No base models available for stacking")
        return np.hstack(stacked_features)


# ============================================================================
# Model Trainers
# ============================================================================

class BaseModelTrainer:
    """Base class for model trainers."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model: Any = None

    def train(self, X, y, **kwargs) -> TrainedModel:
        """Train the model and return a TrainedModel."""
        raise NotImplementedError


class LogisticRegressionTrainer(BaseModelTrainer):
    """Trainer for Model A: Logistic Regression."""

    def train(self, X, y, **kwargs) -> TrainedModel:
        params = self.config
        self.model = LogisticRegression(
            max_iter=params.max_iter,
            class_weight=params.class_weight,
            solver=params.solver,
            random_state=42,
        )
        _fit(self.model, X, y)
        return TrainedModel(
            model_id=params.model_id or "A",
            estimator=self.model,
            feature_set=params.feature_set or "A",
        )


class XGBoostTrainer(BaseModelTrainer):
    """Trainer for basic XGBoost models (B, D)."""

    def train(self, X, y, **kwargs) -> TrainedModel:
        params = self.config
        scale_pos_weight = params.scale_pos_weight
        if scale_pos_weight is None:
            scale_pos_weight = _compute_scale_pos_weight(y)

        xgb_params = {
            "n_estimators": params.n_estimators,
            "max_depth": params.max_depth,
            "learning_rate": params.learning_rate,
            "subsample": params.subsample,
            "colsample_bytree": params.colsample_bytree,
            "min_child_weight": params.min_child_weight,
            "gamma": params.gamma,
            "reg_alpha": params.reg_alpha,
            "reg_lambda": params.reg_lambda,
            "scale_pos_weight": scale_pos_weight,
        }

        estimator, best_iter = _fit_xgb_with_early_stopping(
            X=X,
            y=y,
            params=xgb_params,
            early_stopping_rounds=params.early_stopping_rounds,
        )

        return TrainedModel(
            model_id=params.model_id or "X",
            estimator=estimator,
            feature_set=params.feature_set or "X",
            best_iteration=best_iter,
        )


class XGBoostCThresholder(XGBoostTrainer):
    """Trainer for Model C: XGBoost with prediction threshold."""

    def train(self, X, y, **kwargs) -> TrainedModel:
        result = super().train(X, y, **kwargs)
        result.prediction_threshold = self.config.prediction_threshold
        return result


class XGBoostHardNegativeTrainer(XGBoostTrainer):
    """Trainer for Model E: XGBoost with hard negative mining."""

    def train(self, X, y, **kwargs) -> TrainedModel:
        params = self.config
        scale_pos_weight = params.scale_pos_weight
        if scale_pos_weight is None:
            scale_pos_weight = _compute_scale_pos_weight(y)

        base_params = {
            "n_estimators": params.n_estimators,
            "max_depth": params.max_depth,
            "learning_rate": params.learning_rate,
            "subsample": params.subsample,
            "colsample_bytree": params.colsample_bytree,
            "min_child_weight": params.min_child_weight,
            "gamma": params.gamma,
            "reg_alpha": params.reg_alpha,
            "reg_lambda": params.reg_lambda,
            "scale_pos_weight": scale_pos_weight,
            "max_delta_step": 0,
        }

        # First stage: train base model
        base_model, base_best_iter = _fit_xgb_with_early_stopping(
            X=X, y=y, params=base_params, early_stopping_rounds=30
        )

        # Identify hard negatives
        probs = np.asarray(base_model.predict_proba(X))[:, 1]
        hard_negatives = (np.asarray(y) == 0) & (probs > params.hard_negative_threshold)

        # Create sample weights
        sample_weight = np.ones(len(y), dtype=float)
        sample_weight[hard_negatives] *= params.hard_negative_weight

        # Second stage: train with hard negative mining
        mined_model, mined_best_iter = _fit_xgb_with_early_stopping(
            X=X,
            y=y,
            params=base_params,
            early_stopping_rounds=30,
            sample_weight=sample_weight,
        )

        return TrainedModel(
            model_id=params.model_id or "E",
            estimator=mined_model,
            feature_set=params.feature_set or "AB",
            best_iteration=mined_best_iter,
        )


class CatBoostTrainer(BaseModelTrainer):
    """Trainer for Model F: CatBoost."""

    def train(self, X, y, **kwargs) -> TrainedModel:
        # Note: CatBoost requires separate installation
        # This is a placeholder that falls back to XGBoost if CatBoost is not available
        try:
            from catboost import CatBoostClassifier

            params = self.config
            self.model = CatBoostClassifier(
                iterations=params.catboost_iterations,
                depth=params.catboost_depth,
                learning_rate=params.catboost_learning_rate,
                random_seed=42,
                verbose=False,
            )
            _fit(self.model, X, y)
        except ImportError:
            # Fallback to XGBoost
            self.model = XGBClassifier(
                n_estimators=self.config.catboost_iterations,
                max_depth=self.config.catboost_depth,
                learning_rate=self.config.catboost_learning_rate,
                random_state=42,
                n_jobs=_get_n_jobs(),
            )
            _fit(self.model, X, y)

        return TrainedModel(
            model_id=self.config.model_id or "F",
            estimator=self.model,
            feature_set=self.config.feature_set or "PACK",
        )


class TwoStageXGBoostTrainer(BaseModelTrainer):
    """Trainer for Model H: Two-stage XGBoost."""

    def train(self, X, y, **kwargs) -> TrainedModel:
        params = self.config
        target_recall = params.target_recall

        # Stage 1: Train model to maximize recall
        scale_pos_weight = params.scale_pos_weight
        if scale_pos_weight is None:
            scale_pos_weight = _compute_scale_pos_weight(y)

        # Calculate scale_pos_weight to target high recall
        adjusted_scale_pos_weight = scale_pos_weight * 1.5  # Boost recall

        stage1_params = {
            "n_estimators": params.stage1_n_estimators,
            "max_depth": params.stage1_max_depth,
            "learning_rate": params.stage1_learning_rate,
            "subsample": params.subsample,
            "colsample_bytree": params.colsample_bytree,
            "scale_pos_weight": adjusted_scale_pos_weight,
        }

        stage1_model, stage1_best = _fit_xgb_with_early_stopping(
            X=X, y=y, params=stage1_params, early_stopping_rounds=25
        )

        # Find threshold for target recall
        probs = np.asarray(stage1_model.predict_proba(X))[:, 1]
        thresholds = np.linspace(0.05, 0.95, 100)
        best_threshold = None
        best_recall = 0.0

        for thresh in thresholds:
            preds = (probs >= thresh).astype(int)
            recall = (preds & np.asarray(y)).sum() / max(1, np.asarray(y).sum())
            if recall >= target_recall:
                best_threshold = thresh
                best_recall = recall

        if best_threshold is None:
            best_threshold = 0.05

        # Stage 2: Fine-tune with found threshold
        stage2_params = stage1_params.copy()
        stage2_model, stage2_best = _fit_xgb_with_early_stopping(
            X=X, y=y, params=stage2_params, early_stopping_rounds=25
        )

        return TrainedModel(
            model_id=params.model_id or "H",
            estimator=stage2_model,
            feature_set=params.feature_set or "PACK",
            best_iteration=stage2_best,
            prediction_threshold=best_threshold,
        )


class StackingTrainer(BaseModelTrainer):
    """Trainer for Model G: Stacking ensemble (C + F + H)."""

    def __init__(self, config: ModelConfig, base_models: dict[str, TrainedModel] | None = None):
        super().__init__(config)
        self.base_models = base_models or {}

    def train(self, X, y, **kwargs) -> TrainedModel:
        # Stacking uses predictions from base models as features
        # This requires base models (C, F, H) to be trained first

        if not self.base_models:
            raise ValueError("Stacking requires base_models to be provided")

        # Get predictions from base models
        stacked_features = []
        successful_models = []
        for model_id in ["C", "F", "H"]:
            if model_id in self.base_models:
                try:
                    proba = self.base_models[model_id].predict_proba(X)
                    if proba is not None and len(proba.shape) == 2 and proba.shape[1] == 2:
                        stacked_features.append(proba)
                        successful_models.append(model_id)
                except Exception as e:
                    print(f"Warning: Model {model_id} predict_proba failed during training: {type(e).__name__}: {e}")

        if not stacked_features:
            raise ValueError(
                f"No valid base model predictions for stacking. "
                f"Available models: {list(self.base_models.keys())}, "
                f"Expected: C, F, H"
            )

        print(f"Stacking training: {len(successful_models)} models contributed: {successful_models}")
        X_stacked = np.hstack(stacked_features)
        print(f"Stacking training: X_stacked shape = {X_stacked.shape}")

        # Train meta-learner
        meta_learner = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        )
        _fit(meta_learner, X_stacked, y)

        # Return a StackingModel that properly handles prediction with base models
        return StackingModel(
            meta_learner=meta_learner,
            base_models=self.base_models,
            model_id=self.config.model_id or "G",
        )


# ============================================================================
# Model Factory
# ============================================================================

MODEL_TRAINERS = {
    "logistic_regression": LogisticRegressionTrainer,
    "xgboost": XGBoostTrainer,
    "xgboost_c": XGBoostCThresholder,
    "xgboost_hard_negative": XGBoostHardNegativeTrainer,
    "catboost": CatBoostTrainer,
    "xgboost_two_stage": TwoStageXGBoostTrainer,
    "stacking": StackingTrainer,
}


def create_trainer(config: ModelConfig) -> BaseModelTrainer:
    """Create a model trainer based on configuration."""
    model_type = config.name

    trainer_class = MODEL_TRAINERS.get(model_type)
    if trainer_class is None:
        raise ValueError(
            f"Unknown model type: {model_type}\n"
            f"Available types: {list(MODEL_TRAINERS.keys())}"
        )

    return trainer_class(config)


# ============================================================================
# Convenience Functions
# ============================================================================

def train_model(
    config: ModelConfig,
    X,
    y,
    base_models: dict[str, TrainedModel] | None = None,
) -> TrainedModel:
    """Train a single model based on configuration.

    Args:
        config: Model configuration
        X: Feature matrix
        y: Labels
        base_models: For stacking, dict of trained base models

    Returns:
        TrainedModel instance
    """
    trainer = create_trainer(config)
    if isinstance(trainer, StackingTrainer) and base_models:
        trainer.base_models = base_models
    return trainer.train(X, y)


def train_model_suite_v2(
    feature_result,
    y,
    include: list[str] | None = None,
) -> dict[str, TrainedModel]:
    """Train all models A-H based on feature sets.

    Args:
        feature_result: FeatureSetResult from build_feature_sets_v2
        y: Labels
        include: List of model IDs to train (A, B, C, D, E, F, G, H)

    Returns:
        Dict mapping model_id -> TrainedModel
    """
    if include is None:
        include = list(MODEL_CONFIGS.keys())

    models = {}

    # Get feature matrices
    X_a = feature_result.X_a
    X_ab = feature_result.X_ab
    X_d = feature_result.X_d if feature_result.X_d is not None else X_ab

    # First pass: train all non-stacking models
    # Stacking models (G) depend on C, F, H being trained first
    non_stacking_order = [m for m in include if MODEL_CONFIGS.get(m, {}).get("model_type") != "stacking"]
    stacking_order = [m for m in include if MODEL_CONFIGS.get(m, {}).get("model_type") == "stacking"]

    # Train all non-stacking models first
    for model_id in non_stacking_order:
        if model_id not in MODEL_CONFIGS:
            continue

        model_info = MODEL_CONFIGS[model_id]
        feature_set = model_info["feature_set"]
        model_type = model_info["model_type"]
        params = model_info["params"].copy()
        params["model_id"] = model_id
        params["feature_set"] = feature_set
        params["name"] = model_type

        # Create config
        config = ModelConfig(**params)

        # Select feature matrix
        if feature_set == "A":
            X = X_a
        elif feature_set in ("AB", "PACK"):
            X = X_ab
        elif feature_set == "D":
            X = X_d if X_d is not None else X_ab
        else:
            X = X_a

        # Train model
        models[model_id] = train_model(config, X, y)

    # Second pass: train stacking models (after all base models are ready)
    for model_id in stacking_order:
        if model_id not in MODEL_CONFIGS:
            continue

        model_info = MODEL_CONFIGS[model_id]
        feature_set = model_info["feature_set"]
        model_type = model_info["model_type"]
        params = model_info["params"].copy()
        params["model_id"] = model_id
        params["feature_set"] = feature_set
        params["name"] = model_type

        # Create config
        config = ModelConfig(**params)

        # Select feature matrix
        if feature_set in ("AB", "PACK"):
            X = X_ab
        elif feature_set == "D":
            X = X_d if X_d is not None else X_ab
        elif feature_set == "A":
            X = X_a
        else:
            X = X_ab

        # Train stacking model with all available base models
        models[model_id] = train_model(config, X, y, base_models=models)

    return models


__all__ = [
    "TrainedModel",
    "MODEL_CONFIGS",
    "create_trainer",
    "train_model",
    "train_model_suite_v2",
]
