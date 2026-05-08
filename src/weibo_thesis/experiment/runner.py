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
from ..features.topic_features import build_topic_features
from ..features.lda_cache import LDACache, compute_data_hash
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
        self._vectorizer: Any = None
        self._svd: Any = None
        self._lda_model: Any = None
        self._count_vectorizer: Any = None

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

        # Compute data hash for LDA cache
        if self.config.features.topic_features.enabled:
            self._data_hash = compute_data_hash(self._data)
            self._archive.log(f"Data hash: {self._data_hash[:8]}...")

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
        
        # Use config parameters, fall back to default if not provided
        params = method_info["params"].copy()
        
        # Different methods use different parameters:
        # - hot_binary_v1 uses selection_quantile
        # - hot_binary_top5 uses interaction_quantile
        # - hot_binary_ln only uses label_quantile
        if method == "hot_binary_v1":
            if hasattr(self.config.labeling, 'selection_quantile') and self.config.labeling.selection_quantile is not None:
                params['selection_quantile'] = self.config.labeling.selection_quantile
        elif method == "hot_binary_top5":
            if hasattr(self.config.labeling, 'interaction_quantile') and self.config.labeling.interaction_quantile is not None:
                params['interaction_quantile'] = self.config.labeling.interaction_quantile
        # hot_binary_ln only uses label_quantile, no additional params needed
        
        # label_quantile is common to all methods
        if hasattr(self.config.labeling, 'label_quantile') and self.config.labeling.label_quantile is not None:
            params['label_quantile'] = self.config.labeling.label_quantile

        labeled, weights, threshold = construct_labels(self._data, method=method, **params)
        
        # Update self._data with labeled DataFrame
        self._data = labeled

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
            X_tfidf, names, _, vectorizer, svd = build_tfidf_features(
                df,
                max_features=tfidf_cfg.max_features,
                min_df=tfidf_cfg.min_df,
                max_df=tfidf_cfg.max_df,
                ngram_range=tuple(tfidf_cfg.ngram_range),
                sublinear_tf=tfidf_cfg.sublinear_tf,
                use_svd=tfidf_cfg.use_svd,
                svd_components=tfidf_cfg.svd_components,
                fit=fit,
                vectorizer=self._vectorizer if not fit else None,
                svd=self._svd if not fit else None,
                cache_dir=tfidf_cfg.cache_dir if self.config.use_feature_cache else None,
                cache_key=tfidf_cfg.cache_suffix if self.config.use_feature_cache else None,
            )
            if fit:
                self._vectorizer = vectorizer
                self._svd = svd
            results.append(FeatureResult(matrix=X_tfidf, feature_names=names))

        # Topic features (LDA)
        if feat_cfg.topic_features.enabled:
            self._archive.log("  Building LDA topic features...")
            topic_cfg = feat_cfg.topic_features

            # Try to use cached LDA model
            lda_cache = LDACache()
            data_hash = getattr(self, '_data_hash', None)

            if fit and data_hash is not None:
                # Try to load from cache
                cached = lda_cache.load(
                    data_hash,
                    topic_cfg.n_topics,
                    topic_cfg.max_features,
                    topic_cfg.min_df,
                    topic_cfg.max_df,
                )
                if cached is not None:
                    self._archive.log(f"  Loaded LDA model from cache: {cached['cache_key'][:8]}...")
                    count_vectorizer = cached['count_vectorizer']
                    lda_model = cached['lda_model']
                    topic_words = cached['topic_words']
                    ai_topic_indices = cached['ai_topic_indices']
                else:
                    # Need to train new model
                    count_vectorizer = None
                    lda_model = None
                    topic_words = None
                    ai_topic_indices = None
            else:
                # For transform-only (test set), use pre-fitted models
                count_vectorizer = self._count_vectorizer if hasattr(self, '_count_vectorizer') else None
                lda_model = self._lda_model if hasattr(self, '_lda_model') else None
                topic_words = getattr(self, '_lda_topic_words', None)
                ai_topic_indices = getattr(self, '_lda_ai_topic_indices', set())

            topic_result = build_topic_features(
                df,
                n_topics=topic_cfg.n_topics,
                max_features=topic_cfg.max_features,
                min_df=topic_cfg.min_df,
                max_df=topic_cfg.max_df,
                fit=fit,
                exclude_ai_topics=topic_cfg.exclude_ai_topics,
                count_vectorizer=count_vectorizer,
                lda_model=lda_model,
                topic_words=topic_words,
                ai_topic_indices=ai_topic_indices,
            )

            # Save LDA models and metadata when fitting
            if fit and hasattr(topic_result, 'metadata'):
                metadata = topic_result.metadata
                if '_count_vectorizer' in metadata:
                    self._count_vectorizer = metadata['_count_vectorizer']
                if '_lda_model' in metadata:
                    self._lda_model = metadata['_lda_model']
                if '_topic_words' in metadata:
                    self._lda_topic_words = metadata['_topic_words']
                if '_ai_topic_indices' in metadata:
                    self._lda_ai_topic_indices = metadata['_ai_topic_indices']

                # Save to cache
                if data_hash is not None:
                    cache_key = lda_cache._compute_cache_key(
                        data_hash,
                        topic_cfg.n_topics,
                        topic_cfg.max_features,
                        topic_cfg.min_df,
                        topic_cfg.max_df,
                    )
                    self._archive.log(f"  Saving LDA model to cache: {cache_key[:8]}...")
                    lda_cache.save(
                        cache_key,
                        self._count_vectorizer,
                        self._lda_model,
                        self._lda_topic_words,
                        self._lda_ai_topic_indices,
                    )

            results.append(topic_result)

        return results

    def train_model(self) -> "ExperimentRunner":
        """Train the configured model.

        Returns:
            self for chaining
        """
        model_cfg = self.config.model
        self._archive.log(f"Training model: {model_cfg.name}")

        # Pass the complete model config through. Some final-model
        # experiments rely on fields such as model_id, prediction_threshold,
        # hard_negative_* and two-stage parameters.
        self._model = ModelFactory.create(model_cfg)
        self._model.fit(self._X_train.matrix, self._y_train)

        self._archive.log("Model training completed")

        return self

    def evaluate(self) -> dict[str, float]:
        """Evaluate the trained model.

        Returns:
            Dictionary of metrics
        """
        self._archive.log("Evaluating model...")

        metrics = evaluate_binary_classifier(self._model, self._X_test.matrix, self._y_test)

        for name, value in metrics.items():
            self._archive.log(f"  {name}: {value:.4f}")

        if self.config.save_plots:
            self._generate_plots(metrics)

        return metrics

    def _generate_plots(self, metrics: dict[str, float]) -> None:
        """Generate evaluation plots.

        Args:
            metrics: Evaluation metrics dictionary
        """
        from ..evaluation.evaluate import (
            plot_roc_curve,
            plot_pr_curve,
            plot_confusion_matrix,
            plot_feature_importance,
            get_y_score,
            get_y_pred,
        )

        y_true = self._y_test
        y_score = get_y_score(self._model, self._X_test.matrix)
        y_pred = get_y_pred(self._model, self._X_test.matrix)

        self._archive.log("  Generating plots...")

        fig_roc = plot_roc_curve(y_true, y_score, f"ROC Curve - {self.config.experiment_name}")
        self._archive.save_plot(fig_roc, "roc_curve")
        import matplotlib.pyplot as plt
        plt.close(fig_roc)

        fig_pr = plot_pr_curve(y_true, y_score, f"PR Curve - {self.config.experiment_name}")
        self._archive.save_plot(fig_pr, "pr_curve")
        plt.close(fig_pr)

        fig_cm = plot_confusion_matrix(y_true, y_pred, f"Confusion Matrix - {self.config.experiment_name}")
        self._archive.save_plot(fig_cm, "confusion_matrix")
        plt.close(fig_cm)

        feature_names = self._X_test.feature_names if hasattr(self._X_test, 'feature_names') else None
        fig_fi = plot_feature_importance(
            self._model,
            feature_names=feature_names,
            title=f"Feature Importance - {self.config.experiment_name}",
        )
        if fig_fi is not None:
            self._archive.save_plot(fig_fi, "feature_importance")
            plt.close(fig_fi)

        # 生成4张特征重要性图（带说明）
        self._generate_feature_importance_plots(feature_names, y_true)

    def _generate_feature_importance_plots(
        self,
        feature_names: list[str] | None,
        y_true: np.ndarray,
    ) -> None:
        """生成4张特征重要性图（带说明）

        Args:
            feature_names: 特征名称列表
            y_true: 真实标签
        """
        self._archive.log("  Generating 4 feature importance plots with explanations...")

        try:
            # 获取模型
            model = self._model

            # 计算SHAP值
            X_test = self._X_test.matrix
            if hasattr(X_test, 'toarray'):
                X_test = X_test.toarray()

            # 使用shap库计算SHAP值
            import shap
            import xgboost as xgb

            # 获取底层XGBoost booster对象
            if hasattr(model, 'get_booster'):
                booster = model.get_booster()
            elif hasattr(model, 'model'):
                # 如果model是一个wrapper，获取其内部的booster
                booster = model.model.get_booster() if hasattr(model.model, 'get_booster') else model.model
            else:
                booster = model

            booster_type = booster.__class__.__name__
            if not hasattr(booster, "get_booster") and booster_type not in {"Booster", "XGBClassifier"}:
                self._archive.log(
                    f"    Skipping SHAP plots: TreeExplainer does not support {booster_type}"
                )
                return

            # 使用TreeExplainer计算SHAP值
            explainer = shap.TreeExplainer(booster)
            shap_values = explainer.shap_values(X_test)
            shap_matrix = shap_values

            # 创建SHAP summary
            import pandas as pd
            summary_rows = []
            for i, name in enumerate(feature_names or [f"feature_{i}" for i in range(shap_matrix.shape[1])]):
                feature_shap = shap_matrix[:, i]
                hot_mask = y_true == 1
                cold_mask = y_true == 0
                summary_rows.append({
                    "feature": name,
                    "mean_abs_shap": float(np.mean(np.abs(feature_shap))),
                    "std_abs_shap": float(np.std(np.abs(feature_shap))),
                    "max_abs_shap": float(np.max(np.abs(feature_shap))),
                    "mean_shap": float(np.mean(feature_shap)),
                    "mean_shap_hot": float(np.mean(feature_shap[hot_mask])) if hot_mask.sum() > 0 else np.nan,
                    "mean_shap_cold": float(np.mean(feature_shap[cold_mask])) if cold_mask.sum() > 0 else np.nan,
                })
            summary_df = pd.DataFrame(summary_rows)

            # 保存SHAP summary
            shap_summary_path = self._archive.data_dir / "shap_summary.csv"
            summary_df.to_csv(shap_summary_path, index=False, encoding="utf-8-sig")

            # 生成4张图
            from weibo_thesis.explain import (
                summarize_shap_feature_groups,
                plot_feature_group_comparison,
                export_feature_importance_bar,
            )
            import matplotlib.pyplot as plt
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False

            # 图1: 特征组汇总（TF-IDF聚合 + Topic聚合）
            feature_group_df = summarize_shap_feature_groups(summary_df, tfidf_aggregate=True)
            fig1_path = self._archive.plots_dir / "feature_importance_with_tfidf_and_topic.png"
            plot_feature_group_comparison(
                feature_group_df,
                fig1_path,
                title=f"{self.config.experiment_name} 特征组贡献（TF-IDF+Topic聚合）",
            )
            plt.close('all')

            # 图2: 无TF-IDF和Topic
            non_text_df = summary_df[
                ~summary_df["feature"].str.startswith("tfidf__") &
                ~summary_df["feature"].str.startswith("topic__")
            ].copy()
            if len(non_text_df) > 0:
                fig2_path = self._archive.plots_dir / "feature_importance_without_text.png"
                export_feature_importance_bar(
                    non_text_df,
                    fig2_path,
                    metric="mean_abs_shap",
                    top_n=min(20, len(non_text_df)),
                    title=f"{self.config.experiment_name} 特征重要性（无TF-IDF和Topic）",
                    show_group_label=True,
                )
                plt.close('all')

            # 图3: 只有TF-IDF
            tfidf_df = summary_df[
                summary_df["feature"].str.startswith("tfidf__")
            ].copy()
            if len(tfidf_df) > 0:
                fig3_path = self._archive.plots_dir / "feature_importance_only_tfidf.png"
                export_feature_importance_bar(
                    tfidf_df,
                    fig3_path,
                    metric="mean_abs_shap",
                    top_n=min(30, len(tfidf_df)),
                    title=f"{self.config.experiment_name} TF-IDF词项重要性",
                    show_group_label=True,
                )
                plt.close('all')

            # 图4: 只有Topic
            topic_df = summary_df[
                summary_df["feature"].str.startswith("topic__")
            ].copy()
            if len(topic_df) > 0:
                fig4_path = self._archive.plots_dir / "feature_importance_only_topic.png"
                export_feature_importance_bar(
                    topic_df,
                    fig4_path,
                    metric="mean_abs_shap",
                    top_n=min(20, len(topic_df)),
                    title=f"{self.config.experiment_name} Topic特征重要性",
                    show_group_label=True,
                )
                plt.close('all')

            self._archive.log("    Feature importance plots generated")

        except Exception as e:
            self._archive.log(f"    Feature importance plot generation failed: {str(e)}")
            import traceback
            self._archive.log(traceback.format_exc())

    def predict(self) -> dict[str, Any]:
        """Generate predictions.

        Returns:
            Dictionary with predictions and probabilities
        """
        y_pred, y_proba = predict(self._model, self._X_test.matrix)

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
            if self.config.save_predictions and predictions:
                self._archive.save_predictions(predictions, "predictions")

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

            # Save test data for summary analysis
            y_score = self._model.predict_proba(self._X_test.matrix)
            if y_score.ndim > 1:
                y_score = y_score[:, 1]
            feature_names = self._X_train.feature_names if hasattr(self._X_train, 'feature_names') else None
            self._archive.save_test_data(
                X_test=self._X_test.matrix,
                y_test=self._y_test,
                y_score=y_score,
                feature_names=feature_names,
            )

            # Save metrics
            metrics_df = pd.DataFrame([{
                "model_id": self.config.model.model_id or self.config.model.name,
                "feature_set": self.config.model.feature_set,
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

            # Save model
            if self.config.save_model:
                self._archive.save_model(self._model, "model")

            # Finalize
            self._archive.finalize(summary)

        except Exception as e:
            self._archive.log(f"ERROR: {str(e)}")
            raise

        return ExperimentResult(
            config=self.config,
            train_df=self._train_df,
            test_df=self._test_df,
            X_train=self._X_train.matrix,
            X_test=self._X_test.matrix,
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
