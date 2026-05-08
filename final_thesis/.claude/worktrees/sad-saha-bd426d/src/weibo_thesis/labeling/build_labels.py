"""Label construction methods.

This module provides label construction functionality for popularity/heat prediction.
Labels are constructed from engagement metrics (retweet_num, comment_num, star_num).

Label Construction Methods:
- hot_binary_v1: Entropy-weighted heat score, top 20% as hot (default)
- hot_binary_top5: Stricter top 5% selection for sensitivity analysis
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Default engagement columns for label construction
ENGAGEMENT_COLUMNS = ("comment_num", "star_num", "retweet_num")
TOP5_ENGAGEMENT_COLUMNS = ("retweet_num", "comment_num", "star_num")


def _ensure_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Check that required columns exist."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def _validate_quantile(name: str, value: float) -> None:
    """Validate quantile value is between 0 and 1."""
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")


def _numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Convert columns to numeric, filling NaN with 0."""
    values = df.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    return values.clip(lower=0.0)


def _min_max_scale(values: pd.DataFrame) -> pd.DataFrame:
    """Apply min-max scaling to DataFrame columns."""
    scaled = pd.DataFrame(index=values.index)
    for column in values.columns:
        series = values[column]
        minimum = float(series.min()) if len(series) else 0.0
        maximum = float(series.max()) if len(series) else 0.0
        if math.isclose(maximum, minimum):
            scaled[column] = 1.0
        else:
            scaled[column] = (series - minimum) / (maximum - minimum)
    return scaled


def _entropy_weights(df: pd.DataFrame, columns: Sequence[str]) -> dict[str, float]:
    """Compute entropy-based weights for engagement columns.

    Higher redundancy (lower entropy) means higher weight.
    """
    _ensure_columns(df, columns)
    values = _min_max_scale(_numeric_frame(df, columns))

    if len(values) == 0:
        raise ValueError("cannot compute entropy weights from an empty dataframe")

    if len(values) == 1:
        weight = 1.0 / len(columns)
        return {column: weight for column in columns}

    column_totals = values.sum(axis=0)
    probabilities = values.div(column_totals.replace(0, np.nan), axis=1).fillna(0.0)
    safe_probabilities = probabilities.where(probabilities > 0.0, 1.0)

    entropy_base = np.log(len(values))
    if not np.isfinite(entropy_base) or entropy_base <= 0.0:
        weight = 1.0 / len(columns)
        return {column: weight for column in columns}

    entropy = -(probabilities * np.log(safe_probabilities)).sum(axis=0) / entropy_base
    redundancy = (1.0 - entropy).clip(lower=0.0)
    redundancy_total = float(redundancy.sum())

    if not np.isfinite(redundancy_total) or redundancy_total <= 0.0:
        weight = 1.0 / len(columns)
        return {column: weight for column in columns}

    weights = redundancy / redundancy_total
    return {column: float(weights[column]) for column in columns}


def _total_engagement(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Compute total engagement as sum of engagement columns."""
    numeric = _numeric_frame(df, columns)
    return numeric.sum(axis=1)


def _calibration_subset(
    df: pd.DataFrame,
    *,
    selection_quantile: float,
    value_columns: Sequence[str],
) -> tuple[pd.DataFrame, float]:
    """Select high-interaction subset for calibration.

    Args:
        df: Input DataFrame
        selection_quantile: Top X% selection threshold (e.g., 0.8 means top 20%)
        value_columns: Columns to use for engagement calculation

    Returns:
        Tuple of (subset DataFrame, selection threshold)
    """
    total_engagement = _total_engagement(df, value_columns)
    selection_threshold = float(total_engagement.quantile(selection_quantile))
    subset_mask = total_engagement >= selection_threshold
    subset = df.loc[subset_mask, list(value_columns)].copy()

    if subset.empty:
        subset = df.loc[:, list(value_columns)].copy()

    return subset, selection_threshold


def _strict_calibration_subset(
    df: pd.DataFrame,
    *,
    selection_quantile: float,
    value_columns: Sequence[str],
) -> tuple[pd.DataFrame, float]:
    """Select high-interaction subset with strict inequality.

    Same as _calibration_subset but uses > instead of >=.
    """
    total_engagement = _total_engagement(df, value_columns)
    selection_threshold = float(total_engagement.quantile(selection_quantile))
    subset_mask = total_engagement > selection_threshold
    subset = df.loc[subset_mask, list(value_columns)].copy()

    if subset.empty:
        subset = df.loc[:, list(value_columns)].copy()

    return subset, selection_threshold


def build_labels(
    df: pd.DataFrame,
    quantile: float | None = None,
    *,
    selection_quantile: float = 0.8,
    label_quantile: float = 0.8,
    value_columns: Sequence[str] = ENGAGEMENT_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Build heat/popularity labels using entropy-weighted scoring.

    Method: hot_binary_v1
    1. Select top X% (selection_quantile) of posts by total engagement for calibration
    2. Compute entropy-based weights for each engagement metric
    3. Apply min-max scaling to all posts
    4. Compute weighted heat_score = sum(weight_i * scaled_metric_i)
    5. Label top Y% (label_quantile) of posts as hot (is_hot=1)

    Args:
        df: Input DataFrame with engagement columns
        quantile: Override both selection_quantile and label_quantile
        selection_quantile: Top X% selected for weight calibration (0.8 = top 20%)
        label_quantile: Top Y% labeled as hot (0.8 = top 20% are hot)
        value_columns: Engagement columns to use

    Returns:
        Tuple of (labeled DataFrame, entropy weights, heat threshold)
    """
    if quantile is not None:
        label_quantile = quantile

    _validate_quantile("selection_quantile", selection_quantile)
    _validate_quantile("label_quantile", label_quantile)
    _ensure_columns(df, value_columns)

    labeled = df.copy()
    numeric_values = _numeric_frame(labeled, value_columns)

    # The weights are calibrated only on the high-interaction subset
    calibration_frame, selection_threshold = _calibration_subset(
        labeled,
        selection_quantile=selection_quantile,
        value_columns=value_columns,
    )
    weights = _entropy_weights(calibration_frame, value_columns)
    weight_vector = pd.Series(weights, index=list(value_columns), dtype=float)

    score_basis = _min_max_scale(numeric_values)
    labeled["heat_score"] = score_basis.mul(weight_vector, axis=1).sum(axis=1).astype(float)

    threshold = float(labeled["heat_score"].quantile(label_quantile))
    labeled["is_hot"] = (labeled["heat_score"] >= threshold).astype(int)
    labeled["heat_label"] = labeled["is_hot"]
    labeled.attrs.update(
        {
            "selection_quantile": selection_quantile,
            "selection_threshold": selection_threshold,
            "selection_subset_rows": int(len(calibration_frame)),
            "label_quantile": label_quantile,
            "label_threshold": threshold,
            "labeling_method": "hot_binary_v1",
        }
    )
    return labeled, weights, threshold


def build_top5_labels(
    df: pd.DataFrame,
    *,
    interaction_quantile: float = 0.95,
    label_quantile: float = 0.95,
    value_columns: Sequence[str] = TOP5_ENGAGEMENT_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Build stricter top-5% heat labels.

    Method: hot_binary_top5
    Similar to build_labels but with stricter thresholds for sensitivity analysis.

    Args:
        df: Input DataFrame
        interaction_quantile: Top X% for calibration (default 0.95 = top 5%)
        label_quantile: Top Y% labeled as hot (default 0.95 = top 5%)
        value_columns: Engagement columns

    Returns:
        Tuple of (labeled DataFrame, entropy weights, heat threshold)
    """
    _validate_quantile("interaction_quantile", interaction_quantile)
    _validate_quantile("label_quantile", label_quantile)
    if tuple(value_columns) != TOP5_ENGAGEMENT_COLUMNS:
        raise ValueError(
            "build_top5_labels uses fixed Top-5% engagement columns: "
            f"{TOP5_ENGAGEMENT_COLUMNS!r}"
        )
    _ensure_columns(df, value_columns)

    labeled, _, _ = build_labels(df)
    numeric_values = _numeric_frame(labeled, value_columns)

    calibration_frame, interaction_threshold = _strict_calibration_subset(
        labeled,
        selection_quantile=interaction_quantile,
        value_columns=value_columns,
    )
    weights = _entropy_weights(calibration_frame, value_columns)
    weight_vector = pd.Series(weights, index=list(value_columns), dtype=float)

    interaction_total = _total_engagement(labeled, value_columns)
    labeled["interaction_total"] = interaction_total.astype(float)
    labeled["new_weight_retweet"] = float(weight_vector["retweet_num"])
    labeled["new_weight_comment"] = float(weight_vector["comment_num"])
    labeled["new_weight_star"] = float(weight_vector["star_num"])
    labeled["new_heat_score"] = numeric_values.mul(weight_vector, axis=1).sum(axis=1).astype(float)

    threshold = float(labeled["new_heat_score"].quantile(label_quantile))
    labeled["new_heat_label"] = (labeled["new_heat_score"] > threshold).astype(int)
    labeled.attrs.update(
        {
            "new_interaction_quantile": interaction_quantile,
            "new_interaction_threshold": interaction_threshold,
            "new_interaction_subset_rows": int(len(calibration_frame)),
            "new_label_quantile": label_quantile,
            "new_label_threshold": threshold,
            "labeling_method": "hot_binary_top5",
        }
    )
    return labeled, weights, threshold


def split_dataset(
    df: pd.DataFrame,
    *,
    target_column: str = "is_hot",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train and test sets.

    Uses stratified sampling when possible to maintain class distribution.

    Args:
        df: Input DataFrame
        target_column: Column to use for stratification
        test_size: Fraction of data for test set
        random_state: Random seed

    Returns:
        Tuple of (train DataFrame, test DataFrame)
    """
    stratify = None
    if target_column in df.columns:
        labels = df[target_column]
        label_counts = labels.value_counts(dropna=False)
        if len(label_counts) >= 2 and int(label_counts.min()) >= 2:
            stratify = labels

    return train_test_split(df, test_size=test_size, random_state=random_state, stratify=stratify)


# Registry of available label construction methods
LABEL_METHODS = {
    "hot_binary_v1": {
        "func": build_labels,
        "params": {
            "selection_quantile": 0.8,
            "label_quantile": 0.8,
        },
        "description": "Entropy-weighted heat score, top 20% as hot",
    },
    "hot_binary_top5": {
        "func": build_top5_labels,
        "params": {
            "interaction_quantile": 0.95,
            "label_quantile": 0.95,
        },
        "description": "Stricter top 5% selection for sensitivity analysis",
    },
}


def construct_labels(
    df: pd.DataFrame,
    method: str = "hot_binary_v1",
    **kwargs,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Construct labels using specified method.

    Args:
        df: Input DataFrame
        method: Label construction method name
        **kwargs: Additional parameters for the method

    Returns:
        Tuple of (labeled DataFrame, weights, threshold)
    """
    if method not in LABEL_METHODS:
        raise ValueError(
            f"Unknown label method: {method}\n"
            f"Available methods: {list(LABEL_METHODS.keys())}"
        )

    method_info = LABEL_METHODS[method]
    func = method_info["func"]
    default_params = method_info["params"].copy()
    default_params.update(kwargs)

    return func(df, **default_params)


__all__ = [
    "ENGAGEMENT_COLUMNS",
    "TOP5_ENGAGEMENT_COLUMNS",
    "build_labels",
    "build_top5_labels",
    "split_dataset",
    "construct_labels",
    "LABEL_METHODS",
]
