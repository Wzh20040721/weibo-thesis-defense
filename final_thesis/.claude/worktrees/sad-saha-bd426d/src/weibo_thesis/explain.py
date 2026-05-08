from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import DMatrix


def _unwrap_tree_model(model: Any) -> Any:
    current = model
    visited: set[int] = set()

    while hasattr(current, "estimator") and current.__class__.__name__ == "PredictionThresholdWrapper":
        identifier = id(current)
        if identifier in visited:
            break
        visited.add(identifier)
        current = current.estimator

    return current


def _sigmoid(values: Any) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def summarize_shap_feature_effects(
    *,
    shap_values: Any,
    total_logits: Any,
    feature_names: list[str],
    labels: Any | None = None,
) -> pd.DataFrame:
    shap_array = np.asarray(shap_values, dtype=float)
    if shap_array.ndim != 2:
        raise ValueError("shap_values must be a 2D array")

    logits = np.asarray(total_logits, dtype=float).reshape(-1)
    if logits.shape[0] != shap_array.shape[0]:
        raise ValueError("total_logits length must match the number of SHAP rows")
    if len(feature_names) != shap_array.shape[1]:
        raise ValueError("feature_names length must match the number of SHAP columns")

    full_probability = _sigmoid(logits)[:, None]
    without_feature_probability = _sigmoid(logits[:, None] - shap_array)
    probability_delta = full_probability - without_feature_probability

    summary = pd.DataFrame(
        {
            "feature": list(feature_names),
            "mean_abs_shap": np.abs(shap_array).mean(axis=0),
            "mean_shap": shap_array.mean(axis=0),
            "positive_effect_rate": (shap_array > 0).mean(axis=0),
            "mean_probability_delta": probability_delta.mean(axis=0),
        }
    )

    summary["mean_probability_delta_hot"] = np.nan
    summary["mean_probability_delta_cold"] = np.nan
    if labels is not None:
        label_array = np.asarray(labels).reshape(-1)
        if label_array.shape[0] != shap_array.shape[0]:
            raise ValueError("labels length must match the number of SHAP rows")

        hot_mask = label_array == 1
        cold_mask = label_array == 0
        if hot_mask.any():
            summary["mean_probability_delta_hot"] = probability_delta[hot_mask].mean(axis=0)
        if cold_mask.any():
            summary["mean_probability_delta_cold"] = probability_delta[cold_mask].mean(axis=0)

    return summary.sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)


def aggregate_xgboost_shap_summary(
    model: Any,
    X: Any,
    feature_names: list[str],
    *,
    labels: Any | None = None,
    chunk_size: int = 2048,
) -> pd.DataFrame:
    estimator = _unwrap_tree_model(model)
    if not hasattr(estimator, "get_booster"):
        raise TypeError("aggregate_xgboost_shap_summary requires an XGBoost-compatible estimator")

    row_count = int(getattr(X, "shape", [0])[0])
    if row_count <= 0:
        raise ValueError("X must contain at least one row")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if len(feature_names) <= 0:
        raise ValueError("feature_names must not be empty")

    label_array = None
    if labels is not None:
        label_array = np.asarray(labels).reshape(-1)
        if label_array.shape[0] != row_count:
            raise ValueError("labels length must match the number of rows in X")

    booster = estimator.get_booster()
    feature_count = len(feature_names)
    abs_sum = np.zeros(feature_count, dtype=float)
    shap_sum = np.zeros(feature_count, dtype=float)
    positive_sum = np.zeros(feature_count, dtype=float)
    probability_delta_sum = np.zeros(feature_count, dtype=float)
    hot_probability_delta_sum = np.zeros(feature_count, dtype=float)
    cold_probability_delta_sum = np.zeros(feature_count, dtype=float)
    hot_rows = 0
    cold_rows = 0

    for start in range(0, row_count, chunk_size):
        stop = min(start + chunk_size, row_count)
        X_chunk = X[start:stop]
        contribs = np.asarray(
            booster.predict(
                DMatrix(X_chunk),
                pred_contribs=True,
                validate_features=False,
            ),
            dtype=float,
        )
        if contribs.shape[1] != feature_count + 1:
            raise ValueError("unexpected SHAP contribution width returned by XGBoost")

        shap_chunk = contribs[:, :-1]
        total_logits = contribs.sum(axis=1)
        full_probability = _sigmoid(total_logits)[:, None]
        without_feature_probability = _sigmoid(total_logits[:, None] - shap_chunk)
        probability_delta = full_probability - without_feature_probability

        abs_sum += np.abs(shap_chunk).sum(axis=0)
        shap_sum += shap_chunk.sum(axis=0)
        positive_sum += (shap_chunk > 0).sum(axis=0)
        probability_delta_sum += probability_delta.sum(axis=0)

        if label_array is not None:
            label_chunk = label_array[start:stop]
            hot_mask = label_chunk == 1
            cold_mask = label_chunk == 0

            if hot_mask.any():
                hot_probability_delta_sum += probability_delta[hot_mask].sum(axis=0)
                hot_rows += int(hot_mask.sum())
            if cold_mask.any():
                cold_probability_delta_sum += probability_delta[cold_mask].sum(axis=0)
                cold_rows += int(cold_mask.sum())

    summary = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": abs_sum / row_count,
            "mean_shap": shap_sum / row_count,
            "positive_effect_rate": positive_sum / row_count,
            "mean_probability_delta": probability_delta_sum / row_count,
            "mean_probability_delta_hot": np.nan,
            "mean_probability_delta_cold": np.nan,
        }
    )

    if hot_rows > 0:
        summary["mean_probability_delta_hot"] = hot_probability_delta_sum / hot_rows
    if cold_rows > 0:
        summary["mean_probability_delta_cold"] = cold_probability_delta_sum / cold_rows

    return summary.sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)


def export_feature_importance_bar(
    summary: pd.DataFrame,
    output_png: Path,
    *,
    metric: str,
    top_n: int,
    title: str,
    x_label: str,
) -> Path:
    if metric not in summary.columns:
        raise KeyError(f"metric column '{metric}' was not found in the summary dataframe")

    top_n = max(int(top_n), 1)
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    chart_df = summary.nlargest(top_n, metric).sort_values(metric, ascending=True, kind="stable")
    values = chart_df[metric].astype(float)
    use_signed_colors = values.min() < 0 < values.max()
    colors = ["#3b82f6" if value >= 0 else "#ef4444" for value in values] if use_signed_colors else "#2a6f97"

    fig_height = max(4.6, 0.42 * len(chart_df) + 1.8)
    fig, ax = plt.subplots(figsize=(8.2, fig_height))
    positions = np.arange(len(chart_df), dtype=float)
    labels = chart_df["feature"].astype(str).tolist()
    ax.barh(positions, values, color=colors)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    if use_signed_colors:
        ax.axvline(0.0, color="#6b7280", linewidth=1.0, linestyle="--")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _feature_group_name(feature_name: str) -> str:
    feature_name = str(feature_name)
    if feature_name.startswith("tfidf__word__"):
        return "text_tfidf"
    if feature_name.startswith("meta__"):
        return "time_meta"
    if feature_name.startswith("extra__"):
        return "text_extra"
    if feature_name.startswith("svd_x_time__"):
        return "svd_time_interaction"
    if feature_name.startswith("svd__"):
        return "latent_text_svd"
    if feature_name.startswith("d__"):
        return "feature_d"
    return "other"


def summarize_shap_feature_groups(summary: pd.DataFrame) -> pd.DataFrame:
    if "feature" not in summary.columns:
        raise KeyError("summary dataframe must contain a 'feature' column")
    required_columns = {
        "mean_abs_shap",
        "mean_shap",
        "positive_effect_rate",
        "mean_probability_delta",
        "mean_probability_delta_hot",
        "mean_probability_delta_cold",
    }
    missing = required_columns - set(summary.columns)
    if missing:
        raise KeyError(f"summary dataframe is missing required columns: {sorted(missing)}")

    grouped = summary.copy()
    grouped["feature_group"] = grouped["feature"].map(_feature_group_name)

    aggregated = (
        grouped.groupby("feature_group", dropna=False)
        .agg(
            feature_count=("feature", "count"),
            mean_abs_shap_sum=("mean_abs_shap", "sum"),
            mean_abs_shap_mean=("mean_abs_shap", "mean"),
            mean_shap_mean=("mean_shap", "mean"),
            positive_effect_rate_mean=("positive_effect_rate", "mean"),
            mean_probability_delta_mean=("mean_probability_delta", "mean"),
            mean_probability_delta_hot_mean=("mean_probability_delta_hot", "mean"),
            mean_probability_delta_cold_mean=("mean_probability_delta_cold", "mean"),
        )
        .reset_index()
        .sort_values("mean_abs_shap_sum", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return aggregated


def export_tree_shap_summary(model: Any, X_sample: Any, output_png: Path) -> Path:
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    estimator = _unwrap_tree_model(model)
    sample_values = X_sample.toarray() if hasattr(X_sample, "toarray") else np.asarray(X_sample)

    if hasattr(estimator, "get_booster"):
        contribs = np.asarray(
            estimator.get_booster().predict(
                DMatrix(sample_values),
                pred_contribs=True,
                validate_features=False,
            ),
            dtype=float,
        )
        shap_values = contribs[:, :-1] if contribs.shape[1] == sample_values.shape[1] + 1 else contribs
    else:
        explainer = shap.TreeExplainer(estimator)
        explanation = explainer(sample_values)
        shap_values = explanation.values

    try:
        shap.summary_plot(shap_values, sample_values, show=False, plot_type="dot")
        plt.tight_layout()
        plt.savefig(output_png, dpi=300, bbox_inches="tight")
    finally:
        plt.close("all")

    return output_png


__all__ = [
    "aggregate_xgboost_shap_summary",
    "export_feature_importance_bar",
    "export_tree_shap_summary",
    "summarize_shap_feature_groups",
    "summarize_shap_feature_effects",
]
