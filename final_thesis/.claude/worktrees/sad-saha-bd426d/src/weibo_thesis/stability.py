from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .evaluate import evaluate_binary_classifier, metrics_frame
from .features import FeaturePack, build_feature_sets
from .labeling import split_dataset
from .models import TrainedModel, train_model_suite

DEFAULT_STABILITY_SEEDS: tuple[int, ...] = (11, 17, 23, 29, 35)
DEFAULT_STABILITY_MODELS: tuple[str, ...] = ("A", "B", "C")
_ORDERED_MODELS: tuple[str, ...] = ("A", "B", "C", "RF", "LGBM")


def _matrix_for_feature_set(feature_pack: FeaturePack, feature_set: str):
    return feature_pack.X_ab if feature_set == "A+B" else feature_pack.X_a


def evaluate_stability_for_seed(
    labeled_df: pd.DataFrame,
    *,
    seed: int,
    include: Sequence[str] = DEFAULT_STABILITY_MODELS,
    feature_cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    train_df, test_df = split_dataset(
        labeled_df,
        target_column="is_hot",
        test_size=0.2,
        random_state=seed,
    )

    train_kwargs: dict[str, Any] = {}
    test_kwargs: dict[str, Any] = {}
    if feature_cache_dir is not None:
        train_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": f"stability_seed_{seed}_train",
        }
        test_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": f"stability_seed_{seed}_test",
        }

    train_pack = build_feature_sets(train_df, fit=True, **train_kwargs)
    test_pack = build_feature_sets(
        test_df,
        fit=False,
        vectorizer=train_pack.vectorizer,
        **test_kwargs,
    )
    trained_models = train_model_suite(train_pack, train_df["is_hot"], include=include)

    rows: list[dict[str, Any]] = []
    for model_id, trained in trained_models.items():
        X_test = _matrix_for_feature_set(test_pack, trained.feature_set)
        test_metrics = evaluate_binary_classifier(trained.estimator, X_test, test_df["is_hot"])
        rows.append(
            {
                "seed": int(seed),
                "model_id": model_id,
                "feature_set": trained.feature_set,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "test_precision": float(test_metrics["precision"]),
                "test_recall": float(test_metrics["recall"]),
                "test_f1": float(test_metrics["f1"]),
                "test_roc_auc": float(test_metrics["roc_auc"]),
            }
        )

    return metrics_frame(rows)


def run_multi_split_stability_analysis(
    labeled_df: pd.DataFrame,
    *,
    seeds: Iterable[int] = DEFAULT_STABILITY_SEEDS,
    include: Sequence[str] = DEFAULT_STABILITY_MODELS,
    feature_cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    frames = [
        evaluate_stability_for_seed(
            labeled_df,
            seed=int(seed),
            include=include,
            feature_cache_dir=feature_cache_dir,
        )
        for seed in seeds
    ]
    if not frames:
        return pd.DataFrame(
            columns=[
                "seed",
                "model_id",
                "feature_set",
                "train_rows",
                "test_rows",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_roc_auc",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def summarize_multi_split_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame(
            columns=[
                "model_id",
                "feature_set",
                "split_count",
                "test_precision_mean",
                "test_precision_std",
                "test_recall_mean",
                "test_recall_std",
                "test_f1_mean",
                "test_f1_std",
                "test_roc_auc_mean",
                "test_roc_auc_std",
            ]
        )

    grouped = (
        metrics_df.groupby(["model_id", "feature_set"], as_index=False)
        .agg(
            split_count=("seed", "nunique"),
            test_precision_mean=("test_precision", "mean"),
            test_precision_std=("test_precision", lambda values: values.std(ddof=0)),
            test_recall_mean=("test_recall", "mean"),
            test_recall_std=("test_recall", lambda values: values.std(ddof=0)),
            test_f1_mean=("test_f1", "mean"),
            test_f1_std=("test_f1", lambda values: values.std(ddof=0)),
            test_roc_auc_mean=("test_roc_auc", "mean"),
            test_roc_auc_std=("test_roc_auc", lambda values: values.std(ddof=0)),
        )
        .fillna(0.0)
    )

    order = {name: index for index, name in enumerate(_ORDERED_MODELS)}
    grouped = grouped.sort_values(
        by=["model_id"],
        key=lambda series: series.map(order).fillna(len(order)),
        kind="stable",
    ).reset_index(drop=True)
    return grouped.round(6)


def model_order_is_consistent(
    summary_df: pd.DataFrame,
    *,
    metric: str,
    expected_order: Sequence[str],
) -> bool:
    if summary_df.empty:
        return False
    available = summary_df.set_index("model_id")
    if any(model_id not in available.index for model_id in expected_order):
        return False

    values = [float(available.loc[model_id, metric]) for model_id in expected_order]
    return all(left > right for left, right in zip(values, values[1:]))


__all__ = [
    "DEFAULT_STABILITY_MODELS",
    "DEFAULT_STABILITY_SEEDS",
    "evaluate_stability_for_seed",
    "model_order_is_consistent",
    "run_multi_split_stability_analysis",
    "summarize_multi_split_metrics",
]
