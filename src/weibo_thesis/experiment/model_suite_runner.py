"""Experiment runner for original A-H model suite.

This module re-implements the original models A-H workflow
using the new framework's feature sets and model trainers.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from ..config.loader import ExperimentConfig
from ..data.loaders import load_cleaned_data
from ..labeling.build_labels import construct_labels, split_dataset, LABEL_METHODS
from ..features.feature_sets import build_feature_sets_v2, FeatureSetResult
from ..models.model_trainer import train_model_suite_v2
from ..evaluation.evaluate import evaluate_binary_classifier
from ..output.archive import ExperimentArchive


def run_model_suite(
    config: ExperimentConfig | str | Path,
    include_models: list[str] | None = None,
    max_features: int | None = None,
) -> dict[str, Any]:
    """Run the original model suite with configuration.

    Args:
        config: Experiment configuration
        include_models: List of model IDs to include (A, B, C, D, E, F, G, H)
        max_features: Maximum TF-IDF vocabulary size (overrides config)

    Returns:
        Dictionary with results for each model
    """
    if isinstance(config, (str, Path)):
        config = ExperimentConfig.from_yaml(config)

    # Create archive
    from ..output.archive import ArchiveConfig
    archive = ExperimentArchive(
        experiment_name=config.experiment_name,
        experiment_version=config.experiment_version,
        config=ArchiveConfig(
            output_dir=config.output_dir,
            save_predictions=config.save_predictions,
            save_model=config.save_model,
            save_plots=config.save_plots,
        ),
    )

    archive.log("=" * 60)
    archive.log(f"Running model suite: {config.experiment_name}")
    archive.log("=" * 60)

    start_time = time.time()

    # Load data
    archive.log(f"Loading data...")
    df = load_cleaned_data()
    archive.log(f"Loaded {len(df)} rows")

    # Build labels
    archive.log("Building labels...")
    method = config.labeling.method
    params = {
        "selection_quantile": config.labeling.selection_quantile,
        "label_quantile": config.labeling.label_quantile,
    }
    labeled_df, weights, threshold = construct_labels(df, method=method, **params)
    archive.log(f"Labels built: threshold={threshold:.4f}, hot_rate={labeled_df['is_hot'].mean():.4f}")

    # Split data
    archive.log("Splitting data...")
    train_df, test_df = split_dataset(
        labeled_df,
        target_column="is_hot",
        test_size=config.data_split.test_size,
        random_state=config.data_split.random_state,
    )
    archive.log(f"Train: {len(train_df)}, Test: {len(test_df)}")

    # Build features using new feature sets
    archive.log("Building features...")
    sentiment_dir = Path("data/sentiment") if (Path("data/sentiment").exists()) else None

    # Determine effective max_features
    effective_max_features = max_features if max_features is not None else config.features.tfidf.max_features

    # Build training features
    train_features = build_feature_sets_v2(
        train_df,
        fit=True,
        feature_sets=["A", "AB", "D"],
        sentiment_dir=sentiment_dir,
        max_features=effective_max_features,
    )
    archive.log(f"Training features built: X_a={train_features.X_a.shape}, X_ab={train_features.X_ab.shape}")

    # Build test features using training fitted transformers
    test_features = build_feature_sets_v2(
        test_df,
        fit=False,
        feature_sets=["A", "AB", "D"],
        vectorizer=train_features.vectorizer,
        svd_model=train_features.svd_model,
        sentiment_dir=sentiment_dir,
    )
    archive.log(f"Test features built")

    # Get labels
    y_train = train_df["is_hot"].values
    y_test = test_df["is_hot"].values

    # Train models using new model trainer
    archive.log(f"Training models...")
    trained_models = train_model_suite_v2(
        feature_result=train_features,
        y=y_train,
        include=include_models,
    )
    archive.log("All models trained")

    # Evaluate each model
    results = {}
    for model_id, trained in trained_models.items():
        archive.log(f"Evaluating model {model_id}...")

        # Get appropriate feature matrix
        feature_set = trained.feature_set
        if feature_set == "A":
            X_train = train_features.X_a
            X_test = test_features.X_a
        elif feature_set in ("AB", "PACK"):
            X_train = train_features.X_ab
            X_test = test_features.X_ab
        elif feature_set == "D":
            X_train = train_features.X_d if train_features.X_d is not None else train_features.X_ab
            X_test = test_features.X_d if test_features.X_d is not None else test_features.X_ab
        else:
            X_train = train_features.X_a
            X_test = test_features.X_a

        # Use the trained model directly (handles stacking properly via predict method)
        train_metrics = evaluate_binary_classifier(trained, X_train, y_train)
        test_metrics = evaluate_binary_classifier(trained, X_test, y_test)

        results[model_id] = {
            "feature_set": trained.feature_set,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "model": trained,
        }

        archive.log(f"  {model_id}: test_f1={test_metrics['f1']:.4f}, test_roc_auc={test_metrics['roc_auc']:.4f}")

    elapsed = time.time() - start_time

    # Save results
    archive.save_config(config.to_dict(), "experiment_config")

    # Save metrics
    metrics_rows = []
    for model_id, result in results.items():
        row = {
            "model_id": model_id,
            "feature_set": result["feature_set"],
        }
        for prefix, metrics in [("train", result["train_metrics"]), ("test", result["test_metrics"])]:
            for metric_name, value in metrics.items():
                row[f"{prefix}_{metric_name}"] = value
        metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)
    archive.save_metrics(metrics_df, "all_models_metrics")

    # Finalize
    summary = {
        "elapsed_seconds": elapsed,
        "num_models": len(results),
        "models": list(results.keys()),
    }
    archive.finalize(summary)

    return {
        "results": results,
        "archive_path": archive.run_path,
        "elapsed_seconds": elapsed,
    }
