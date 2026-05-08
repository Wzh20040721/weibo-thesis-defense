from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ENGAGEMENT_COLUMNS = ("comment_num", "star_num", "retweet_num")
TOP5_ENGAGEMENT_COLUMNS = ("retweet_num", "comment_num", "star_num")


def _ensure_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def _validate_quantile(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")


def _numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    values = df.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    return values.clip(lower=0.0)


def _min_max_scale(values: pd.DataFrame) -> pd.DataFrame:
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
    numeric = _numeric_frame(df, columns)
    return numeric.sum(axis=1)


def _calibration_subset(
    df: pd.DataFrame,
    *,
    selection_quantile: float,
    value_columns: Sequence[str],
) -> tuple[pd.DataFrame, float]:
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
    if quantile is not None:
        label_quantile = quantile

    _validate_quantile("selection_quantile", selection_quantile)
    _validate_quantile("label_quantile", label_quantile)
    _ensure_columns(df, value_columns)

    labeled = df.copy()
    numeric_values = _numeric_frame(labeled, value_columns)

    # The weights are calibrated only on the high-interaction subset, not on all rows.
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
    # Legacy heat_score stays on min-max-scaled inputs; the Top-5% experiment
    # intentionally uses raw weighted counts for new_heat_score.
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
    stratify = None
    if target_column in df.columns:
        labels = df[target_column]
        label_counts = labels.value_counts(dropna=False)
        if len(label_counts) >= 2 and int(label_counts.min()) >= 2:
            stratify = labels

    return train_test_split(df, test_size=test_size, random_state=random_state, stratify=stratify)
