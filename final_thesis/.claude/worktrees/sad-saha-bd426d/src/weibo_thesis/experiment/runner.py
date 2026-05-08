"""Configuration-driven experiment runner.

This module provides the main entry point for running experiments:
- Load configuration
- Load/prepare data
- Build labels
- Build features
- Train models
- Evaluate results
- Archive outputs
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

from ..config.loader import ExperimentConfig, LabelingConfig, FeatureConfig, ModelConfig
from ..data.loaders import load_cleaned_data
from ..labeling.build_labels import build_labels, split_dataset, construct_labels, LABEL_METHODS
from ..features.text_features import build_text_features
from ..features.time_features import build_time_features
from ..features.stat_features import build_stat_features
from ..features.sentiment_features import build_sentiment_features
from ..features.tfidf_features import build_tfidf_features
from ..features.base import FeatureResult, concatenate_features
from ..models.model_factory import ModelFactory
from ..models.training import predict
from ..evaluation.evaluate import evaluate_binary_classifier, metrics_frame
from ..output.archive import ExperimentArchive, ArchiveConfig


@dataclass
class ExperimentResult:
    """Container for experiment results."""
    config: ExperimentConfig
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: sparse.csr_matrix | np.ndarray
    X_test: sparse.csr_matrix | np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    model: Any
    metrics: dict[str, float]
    predictions: dict[str, Any]
    archive_path: Path
    elapsed_seconds: float
    label_attrs: dict[str, Any] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)


class ExperimentRunner:
    """Configuration-driven experiment runner.

    This class orchestrates the full experiment pipeline:
    1. Load configuration
    2. Load data
    3. Build labels
    4. Build features
    5. Train model
    6. Evaluate
    7. Archive results
    """

    def __init__(self, config: ExperimentConfig | str | Path):
        """Initialize the experiment runner.

        Args:
            config: ExperimentConfig object or path to config file
        """
        if isinstance(config, (str, Path)):
            config = ExperimentConfig.from_yaml(config)
        self.config = config
        self._archive: ExperimentArchive | None = None
        self._data: pd.DataFrame | None = None
        self._train_df: pd.DataFrame | None = None
        self._test_df: pd.DataFrame | None = None
        self._X_train: Any = None
        self._X_test: Any = None
        self._y_train: np.ndarray | None = None
        self._y_test: np.ndarray | None = None
        self._model: Any = None
        self._label_attrs: dict[str, Any] = {}

    def load_data(self) -> "ExperimentRunner":
        """Load the cleaned base table.

        Returns:
            self for chaining
        """
        self._archive.log(f"Loading data from {self.config.data_version}")

        if self.config.data_version == "weibo_ai_cleaned":
            path = None
        else:
            path = self.config.data_version

        self._data = load_cleaned_data(path)
        self._archive.log(f"Loaded {len(self._data)} rows, {len(self._data.columns)} columns")

        return self

    def build_labels(self) -> "ExperimentRunner":
        """Build labels using the configured method.

        Returns:
            self for chaining
        """
        method = self.config.labeling.method
        self._archive.log(f"Building labels with method: {method}")

        if method not in LABEL_METHODS:
            raise ValueError(
                f"Unknown label method: {method}\n"
                f"Available: {list(LABEL_METHODS.keys())}"
            )

        method_info = LABEL_METHODS[method]
        params = method_info["params"].copy()

        labeled, weights, threshold = construct_labels(self._data, method=method, **params)

        self._label_attrs = {
            "method": method,
            "method_description": method_info["description"],
            "weights": weights,
            "threshold": threshold,
            "selection_quantile": labeled.attrs.get("selection_quantile"),
            "label_quantile": labeled.attrs.get("label_quantile"),
        }

        self._archive.log(
            f"Labels built: method={method}, threshold={threshold:.4f}, "
            f"hot_rate={labeled['is_hot'].mean():.4f}"
        )

        return self

    def split_data(self) -> "ExperimentRunner":
        """Split data into train and test sets.

        Returns:
            self for chaining
        """
        self._archive.log(
            f"Splitting data: test_size={self.config.data_split.test_size}, "
            f"random_state={self.config.data_split.random_state}"
        )

        stratify = None
        if self.config.data_split.stratify and "is_hot" in self._data.columns:
            labels = self._data["is_hot"]
            if labels.value_counts().min() >= 2:
                stratify = labels

        self._train_df, self._test_df = train_test_split(
            self._data,
            test_size=self.config.data_split.test_size,
            random_state=self.config.data_split.random_state,
            stratify=stratify,
        )

        self._archive.log(
            f"Data split: train={len(self._train_df)}, test={len(self._test_df)}"
        )

        return self

    def build_features(self) -> "ExperimentRunner":
        """Build features for train and test sets.

        Returns:
            self for chaining
        """
        self._archive.log("Building features...")

        # Get feature configuration
        feat_cfg = self.config.features

        # Build features for training set
        train_results = self._build_features_for_split(self._train_df, fit=True)

        # Build features for test set (transform only)
        test_results = self._build_features_for_split(self._test_df, fit=False)

        # Concatenate all features
        self._X_train = concatenate_features(*train_results)
        self._X_test = concatenate_features(*test_results)

        # Extract labels
        self._y_train = self._train_df["is_hot"].values
        self._y_test = self._test_df["is_hot"].values

        self._archive.log(
            f"Features built: train_shape={self._X_train.shape}, test_shape={self._X_test.shape}"
        )

        return self

    def _build_features_for_split(
        self,
        df: pd.DataFrame,
        fit: bool = True,
    ) -> list[FeatureResult]:
        """Build all enabled features for a data split.

        Args:
            df: DataFrame
            fit: Whether to fit transformers

        Returns:
            List of FeatureResults
        """
        results = []
        feat_cfg = self.config.features

        # Text features
        if feat_cfg.text_features.enabled:
            self._archive.log("  Building text features...")
            text_result = build_text_features(
                df,
                enabled_features=feat_cfg.text_features.features or None,
                fit=fit,
            )
            results.append(text_result)

        # Time features
        if feat_cfg.time_features.enabled:
            self._archive.log("  Building time features...")
            time_result = build_time_features(
                df,
                enabled_features=feat_cfg.time_features.features or None,
                fit=fit,
            )
            results.append(time_result)

        # Statistical features
        if feat_cfg.stat_features.enabled:
            self._archive.log("  Building statistical features...")
            stat_result = build_stat_features(
                df,
                enabled_features=feat_cfg.stat_features.features or None,
                fit=fit,
            )
            results.append(stat_result)

        # Sentiment features
        if feat_cfg.sentiment_features.enabled:
            self._archive.log("  Building sentiment features...")
            sentiment_result = build_sentiment_features(
                df,
                enabled_features=feat_cfg.sentiment_features.features or None,
                fit=fit,
            )
            results.append(sentiment_result)

        # TF-IDF features
        if feat_cfg.tfidf.enabled:
            self._archive.log("  Building TF-IDF features...")
            tfidf_cfg = feat_cfg.tfidf
            X_tfidf, names, _, _, _ = build_tfidf_features(
                df,
                max_features=tfidf_cfg.max_features,
                min_df=tfidf_cfg.min_df,
                max_df=tfidf_cfg.max_df,
                ngram_range=tuple(tfidf_cfg.ngram_range),
                sublinear_tf=tfidf_cfg.sublinear_tf,
                use_svd=tfidf_cfg.use_svd,
                svd_components=tfidf_cfg.svd_components,
                fit=fit,
            )
            results.append(FeatureResult(matrix=X_tfidf, feature_names=names))

        return results

    def train_model(self) -> "ExperimentRunner":
        """Train the configured model.

        Returns:
            self for chaining
        """
        model_cfg = self.config.model
        self._archive.log(f"Training model: {model_cfg.name}")

        # Create model from config
        mc = MC(
            name=model_cfg.name,
            task_type=model_cfg.task_type,
            n_estimators=model_cfg.n_estimators,
            max_depth=model_cfg.max_depth,
            learning_rate=model_cfg.learning_rate,
            subsample=model_cfg.subsample,
            colsample_bytree=model_cfg.colsample_bytree,
            max_iter=model_cfg.max_iter,
            solver=model_cfg.solver,
            class_weight=model_cfg.class_weight,
            early_stopping_rounds=model_cfg.early_stopping_rounds,
            random_state=42,  # Use fixed seed for reproducibility
        )

        self._model = ModelFactory.create(mc)
        self._model.fit(self._X_train, self._y_train)

        self._archive.log("Model training completed")

        return self

    def evaluate(self) -> dict[str, float]:
        """Evaluate the trained model.

        Returns:
            Dictionary of metrics
        """
        self._archive.log("Evaluating model...")

        metrics = evaluate_binary_classifier(self._model, self._X_test, self._y_test)

        for name, value in metrics.items():
            self._archive.log(f"  {name}: {value:.4f}")

        return metrics

    def predict(self) -> dict[str, Any]:
        """Generate predictions.

        Returns:
            Dictionary with predictions and probabilities
        """
        y_pred, y_proba = predict(self._model, self._X_test)

        return {
            "y_pred": y_pred,
            "y_proba": y_proba[:, 1] if y_proba.ndim > 1 else y_proba,
            "test_indices": self._test_df.index.tolist(),
        }

    def run(self) -> ExperimentResult:
        """Run the full experiment pipeline.

        Returns:
            ExperimentResult with all outputs
        """
        self._archive = ExperimentArchive(
            experiment_name=self.config.experiment_name,
            experiment_version=self.config.experiment_version,
            config=ArchiveConfig(
                output_dir=self.config.output_dir,
                save_predictions=self.config.save_predictions,
                save_model=self.config.save_model,
                save_plots=self.config.save_plots,
            ),
        )

        self._archive.log("=" * 60)
        self._archive.log(f"Starting experiment: {self.config.experiment_name}")
        self._archive.log("=" * 60)

        start_time = time.time()

        try:
            # Run pipeline
            self.load_data()
            self.build_labels()
            self.split_data()
            self.build_features()
            self.train_model()

            # Evaluate
            metrics = self.evaluate()

            # Predict
            predictions = self.predict() if self.config.save_predictions else {}

            elapsed = time.time() - start_time

            # Build summary
            summary = {
                "dataset_rows": len(self._data),
                "train_rows": len(self._train_df),
                "test_rows": len(self._test_df),
                "features": self._X_train.shape[1] if hasattr(self._X_train, 'shape') else 0,
                "metrics": metrics,
                "label_method": self._label_attrs.get("method"),
            }

            # Archive results
            self._archive.save_config(self.config.to_dict(), "experiment_config")

            # Save metrics
            metrics_df = pd.DataFrame([{
                "model_id": self.config.model.name,
                "feature_set": "combined",
                **{f"test_{k}": v for k, v in metrics.items()},
            }])
            self._archive.save_metrics(metrics_df, "evaluation_metrics")

            # Save label info
            label_info = {
                "method": self._label_attrs.get("method"),
                "threshold": self._label_attrs.get("threshold"),
                "weights": self._label_attrs.get("weights"),
            }
            self._archive.save_config(label_info, "label_info")

            # Finalize
            self._archive.finalize(summary)

        except Exception as e:
            self._archive.log(f"ERROR: {str(e)}")
            raise

        return ExperimentResult(
            config=self.config,
            train_df=self._train_df,
            test_df=self._test_df,
            X_train=self._X_train,
            X_test=self._X_test,
            y_train=self._y_train,
            y_test=self._y_test,
            model=self._model,
            metrics=metrics,
            predictions=predictions,
            archive_path=self._archive.run_path,
            elapsed_seconds=elapsed,
            label_attrs=self._label_attrs,
            feature_names=self._X_train.feature_names if hasattr(self._X_train, 'feature_names') else [],
        )


def run_experiment(
    config: ExperimentConfig | str | Path,
) -> ExperimentResult:
    """Convenience function to run an experiment.

    Args:
        config: ExperimentConfig or path to config file

    Returns:
        ExperimentResult
    """
    runner = ExperimentRunner(config)
    return runner.run()
