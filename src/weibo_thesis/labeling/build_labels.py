"""Label construction methods.

This module provides label construction functionality for popularity/heat prediction.
Labels are constructed from engagement metrics (retweet_num, comment_num, star_num).

Label Construction Methods:
- hot_binary_v1: Entropy-weighted heat score, top 20% as hot (default)
- hot_binary_top5: Stricter top 5% selection for sensitivity analysis
- hot_binary_ln: Log-transformed total engagement, threshold based on quantile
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


def build_ln_labels(
    df: pd.DataFrame,
    *,
    label_quantile: float = 0.5,
    value_columns: Sequence[str] = ENGAGEMENT_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Build heat labels using log-transformed total engagement.

    Method: hot_binary_ln
    1. Calculate total engagement = comment_num + star_num + retweet_num
    2. Apply log(engagement + 1) transformation
    3. Label posts with log_engagement > n-quantile as hot

    Args:
        df: Input DataFrame with engagement columns
        label_quantile: Quantile threshold for hot labeling (0.5 = median, 0.8 = top 20%)
        value_columns: Engagement columns to sum

    Returns:
        Tuple of (labeled DataFrame, weights dict, threshold)
    """
    _validate_quantile("label_quantile", label_quantile)
    _ensure_columns(df, value_columns)

    labeled = df.copy()
    numeric_values = _numeric_frame(labeled, value_columns)
    
    # Calculate total engagement and apply log transformation
    total_engagement = numeric_values.sum(axis=1)
    labeled["ln_heat_score"] = np.log1p(total_engagement).astype(float)
    
    # Calculate threshold based on quantile
    # For label_quantile=0.5, we want posts > median to be hot
    # This means threshold is at (1 - label_quantile) quantile
    threshold_quantile = 1.0 - label_quantile
    threshold = float(labeled["ln_heat_score"].quantile(threshold_quantile))
    
    # Label posts with log_engagement > threshold as hot
    labeled["is_hot"] = (labeled["ln_heat_score"] > threshold).astype(int)
    labeled["heat_label"] = labeled["is_hot"]
    
    # No entropy weights for this method
    weights = {"ln_transform": True}
    
    labeled.attrs.update(
        {
            "label_quantile": label_quantile,
            "label_threshold": threshold,
            "labeling_method": "hot_binary_ln",
            "ln_transform": True,
        }
    )
    
    return labeled, weights, threshold


def _assign_follower_group(
    followers_count: float,
    group_boundaries: list[float],
) -> int:
    """Assign a follower count to a group index based on boundaries.
    
    Args:
        followers_count: Number of followers
        group_boundaries: List of boundary values, e.g., [1000, 10000, 100000]
        
    Returns:
        Group index (0-based)
    """
    if pd.isna(followers_count):
        return 0
    
    group_idx = 0
    for boundary in group_boundaries:
        if followers_count >= boundary:
            group_idx += 1
        else:
            break
    
    return group_idx


def build_labels_by_followers(
    df: pd.DataFrame,
    *,
    selection_quantile: float = 0.8,
    label_quantile: float = 0.8,
    group_boundaries: list[float] = [1000, 10000, 100000, 1000000],
    followers_column: str = "followers_count",
    value_columns: Sequence[str] = ENGAGEMENT_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Build heat labels using entropy-weighted scoring within follower groups.

    Method: hot_binary_followers
    1. Merge follower count information if available
    2. Assign posts to follower groups based on group_boundaries
    3. Within each group, apply v1 entropy-weighted heat scoring
    4. Label posts in top Y% of their respective group as hot (is_hot=1)

    Args:
        df: Input DataFrame with engagement columns
        selection_quantile: Top X% selected for weight calibration within each group
        label_quantile: Top Y% labeled as hot within each group
        group_boundaries: List of boundary values for follower groups
            e.g., [1000, 10000, 100000, 1000000] creates 5 groups:
            - Group 0: followers < 1000
            - Group 1: 1000 <= followers < 10000
            - Group 2: 10000 <= followers < 100000
            - Group 3: 100000 <= followers < 1000000
            - Group 4: followers >= 1000000
        followers_column: Name of the followers count column
        value_columns: Engagement columns to use

    Returns:
        Tuple of (labeled DataFrame, dict of group weights, average threshold)
    """
    _validate_quantile("selection_quantile", selection_quantile)
    _validate_quantile("label_quantile", label_quantile)
    _ensure_columns(df, value_columns)

    labeled = df.copy()
    
    # Check if followers column exists, if not create it
    if followers_column not in labeled.columns:
        labeled[followers_column] = 0.0
    
    # Assign follower groups
    labeled["follower_group"] = labeled[followers_column].apply(
        lambda x: _assign_follower_group(x, group_boundaries)
    )
    
    # Store group information
    num_groups = len(group_boundaries) + 1
    group_weights = {}
    group_thresholds = {}
    
    # Process each group separately
    all_heat_scores = []
    
    for group_id in range(num_groups):
        group_mask = labeled["follower_group"] == group_id
        group_df = labeled.loc[group_mask].copy()
        
        if len(group_df) == 0:
            continue
        
        # Apply v1 method within the group
        numeric_values = _numeric_frame(group_df, value_columns)
        
        # Calibration subset selection
        calibration_frame, selection_threshold = _calibration_subset(
            group_df,
            selection_quantile=selection_quantile,
            value_columns=value_columns,
        )
        
        # Compute entropy weights
        weights = _entropy_weights(calibration_frame, value_columns)
        weight_vector = pd.Series(weights, index=list(value_columns), dtype=float)
        
        # Min-max scaling and weighted score
        score_basis = _min_max_scale(numeric_values)
        heat_scores = score_basis.mul(weight_vector, axis=1).sum(axis=1)
        
        # Store scores
        labeled.loc[group_mask, "heat_score"] = heat_scores.values
        
        # Compute group-specific threshold
        threshold = float(heat_scores.quantile(label_quantile))
        group_thresholds[group_id] = threshold
        
        # Store group weights
        group_weights[group_id] = {
            "weights": weights,
            "selection_threshold": selection_threshold,
            "calibration_size": len(calibration_frame),
        }
        
        all_heat_scores.extend(heat_scores.values)
    
    # Compute overall threshold as average of group thresholds
    overall_threshold = float(np.mean(list(group_thresholds.values())))
    
    # Label posts as hot based on their heat_score
    labeled["is_hot"] = (labeled["heat_score"] >= overall_threshold).astype(int)
    labeled["heat_label"] = labeled["is_hot"]
    
    labeled.attrs.update(
        {
            "selection_quantile": selection_quantile,
            "label_quantile": label_quantile,
            "label_threshold": overall_threshold,
            "labeling_method": "hot_binary_followers",
            "group_boundaries": group_boundaries,
            "num_groups": num_groups,
            "group_weights": group_weights,
            "group_thresholds": group_thresholds,
        }
    )
    
    return labeled, group_weights, overall_threshold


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
    "hot_binary_ln": {
        "func": build_ln_labels,
        "params": {
            "label_quantile": 0.5,
        },
        "description": "Log-transformed total engagement, posts > n-quantile are hot",
    },
    "hot_binary_followers": {
        "func": build_labels_by_followers,
        "params": {
            "selection_quantile": 0.8,
            "label_quantile": 0.8,
            "group_boundaries": [1000, 10000, 100000, 1000000],
        },
        "description": "Entropy-weighted heat score within follower groups",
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
    "build_ln_labels",
    "build_labels_by_followers",
    "split_dataset",
    "construct_labels",
    "LABEL_METHODS",
]
