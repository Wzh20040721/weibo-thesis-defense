"""Model explanation and SHAP-based analysis.

This module provides SHAP-based feature importance analysis with:
- Aggregation of TF-IDF features as a group
- Topic information display in visualizations
- Feature group summarization
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _setup_chinese_font():
    """Setup matplotlib for Chinese font support."""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def aggregate_xgboost_shap_summary(
    model: Any,
    X: Any,
    feature_names: list[str],
    labels: np.ndarray | pd.Series | None = None,
    chunk_size: int = 4096,
) -> pd.DataFrame:
    """Compute SHAP summary for XGBoost model with feature grouping.

    Args:
        model: Trained XGBoost model
        X: Feature matrix
        feature_names: List of feature names
        labels: Labels for separating hot/cold samples
        chunk_size: Chunk size for batch processing

    Returns:
        DataFrame with feature importance metrics
    """
    try:
        booster = model.get_booster() if hasattr(model, 'get_booster') else model
        if hasattr(booster, 'predict'):
            X_dmatrix = booster
        else:
            X_dmatrix = booster
    except Exception:
        booster = model

    try:
        if hasattr(booster, 'n_features'):
            contribs = booster.predict(booster, pred_contribs=True)
        else:
            contribs = booster.predict(booster, pred_contribs=True)
    except Exception:
        try:
            import xgboost as xgb
            dmatrix = xgb.DMatrix(X)
            contribs = booster.predict(dmatrix, pred_contribs=True)
        except Exception:
            contribs = model.predict(X, pred_contribs=True)

    shap_values = np.asarray(contribs[:, :-1], dtype=float)
    base_values = np.asarray(contribs[:, -1], dtype=float)

    rows = []
    for i, name in enumerate(feature_names):
        feature_shap = shap_values[:, i]
        row = {
            "feature": name,
            "mean_abs_shap": float(np.mean(np.abs(feature_shap))),
            "std_abs_shap": float(np.std(np.abs(feature_shap))),
            "max_abs_shap": float(np.max(np.abs(feature_shap))),
            "mean_shap": float(np.mean(feature_shap)),
        }

        if labels is not None:
            y = np.asarray(labels)
            hot_mask = y == 1
            cold_mask = y == 0

            if hot_mask.sum() > 0:
                hot_shap = feature_shap[hot_mask]
                row["mean_shap_hot"] = float(np.mean(hot_shap))
                row["mean_abs_shap_hot"] = float(np.mean(np.abs(hot_shap)))
                row["mean_probability_delta_hot"] = float(np.mean(hot_shap))
            else:
                row["mean_shap_hot"] = np.nan
                row["mean_abs_shap_hot"] = np.nan
                row["mean_probability_delta_hot"] = np.nan

            if cold_mask.sum() > 0:
                cold_shap = feature_shap[cold_mask]
                row["mean_shap_cold"] = float(np.mean(cold_shap))
                row["mean_abs_shap_cold"] = float(np.mean(np.abs(cold_shap)))
                row["mean_probability_delta_cold"] = float(np.mean(cold_shap))
            else:
                row["mean_shap_cold"] = np.nan
                row["mean_abs_shap_cold"] = np.nan
                row["mean_probability_delta_cold"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_shap_feature_groups(
    summary_df: pd.DataFrame,
    tfidf_aggregate: bool = True,
) -> pd.DataFrame:
    """Summarize SHAP values by feature groups with TF-IDF aggregation.

    Args:
        summary_df: SHAP summary DataFrame from aggregate_xgboost_shap_summary
        tfidf_aggregate: Whether to aggregate TF-IDF word features as a group

    Returns:
        DataFrame with feature group summaries
    """
    rows = []

    tfidf_mask = summary_df["feature"].str.startswith("tfidf__word__")
    svd_mask = summary_df["feature"].str.startswith("tfidf__svd__")
    topic_mask = summary_df["feature"].str.startswith("topic__")
    meta_mask = summary_df["feature"].str.startswith("meta__")
    extra_mask = summary_df["feature"].str.startswith("extra__")
    stat_mask = summary_df["feature"].str.startswith("stat__")

    if tfidf_aggregate and tfidf_mask.sum() > 0:
        tfidf_group = summary_df[tfidf_mask]
        row = {
            "feature_group": "text_tfidf",
            "feature_count": int(tfidf_mask.sum()),
            "mean_abs_shap_sum": float(tfidf_group["mean_abs_shap"].sum()),
            "mean_abs_shap_mean": float(tfidf_group["mean_abs_shap"].mean()),
            "max_abs_shap": float(tfidf_group["max_abs_shap"].max()),
        }
        for col in ["mean_shap_hot", "mean_abs_shap_hot", "mean_probability_delta_hot",
                    "mean_shap_cold", "mean_abs_shap_cold", "mean_probability_delta_cold"]:
            if col in tfidf_group.columns:
                row[col] = float(tfidf_group[col].mean())
        rows.append(row)

    if svd_mask.sum() > 0:
        svd_group = summary_df[svd_mask]
        row = {
            "feature_group": "text_svd",
            "feature_count": int(svd_mask.sum()),
            "mean_abs_shap_sum": float(svd_group["mean_abs_shap"].sum()),
            "mean_abs_shap_mean": float(svd_group["mean_abs_shap"].mean()),
            "max_abs_shap": float(svd_group["max_abs_shap"].max()),
        }
        for col in ["mean_shap_hot", "mean_abs_shap_hot", "mean_probability_delta_hot",
                    "mean_shap_cold", "mean_abs_shap_cold", "mean_probability_delta_cold"]:
            if col in svd_group.columns:
                row[col] = float(svd_group[col].mean())
        rows.append(row)

    if topic_mask.sum() > 0:
        topic_group = summary_df[topic_mask]
        row = {
            "feature_group": "topic_features",
            "feature_count": int(topic_mask.sum()),
            "mean_abs_shap_sum": float(topic_group["mean_abs_shap"].sum()),
            "mean_abs_shap_mean": float(topic_group["mean_abs_shap"].mean()),
            "max_abs_shap": float(topic_group["max_abs_shap"].max()),
        }
        for col in ["mean_shap_hot", "mean_abs_shap_hot", "mean_probability_delta_hot",
                    "mean_shap_cold", "mean_abs_shap_cold", "mean_probability_delta_cold"]:
            if col in topic_group.columns:
                row[col] = float(topic_group[col].mean())
        rows.append(row)

    other_features = ~(tfidf_mask | svd_mask | topic_mask)
    if other_features.sum() > 0:
        for feature in summary_df[other_features]["feature"]:
            feat_row = summary_df[summary_df["feature"] == feature].iloc[0]
            row = {
                "feature_group": feature,
                "feature_count": 1,
                "mean_abs_shap_sum": float(feat_row["mean_abs_shap"]),
                "mean_abs_shap_mean": float(feat_row["mean_abs_shap"]),
                "max_abs_shap": float(feat_row["max_abs_shap"]),
            }
            for col in ["mean_shap_hot", "mean_abs_shap_hot", "mean_probability_delta_hot",
                        "mean_shap_cold", "mean_abs_shap_cold", "mean_probability_delta_cold"]:
                if col in feat_row.index:
                    row[col] = float(feat_row[col]) if pd.notna(feat_row[col]) else np.nan
            rows.append(row)

    return pd.DataFrame(rows)


def export_feature_importance_bar(
    summary_df: pd.DataFrame,
    output_path: Path | str,
    metric: str = "mean_abs_shap",
    top_n: int = 20,
    title: str = "Feature Importance",
    x_label: str = "Mean |SHAP|",
    show_group_label: bool = True,
) -> Path:
    """Export feature importance bar chart with TF-IDF aggregation.

    Args:
        summary_df: SHAP summary DataFrame
        output_path: Output path for the figure
        metric: Metric to use for importance
        top_n: Number of top features to show
        title: Plot title
        x_label: X-axis label
        show_group_label: Whether to show simplified group labels

    Returns:
        Path to saved figure
    """
    _setup_chinese_font()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if metric not in summary_df.columns:
        metric = "mean_abs_shap_sum" if "mean_abs_shap_sum" in summary_df.columns else "mean_abs_shap"

    chart_df = summary_df.sort_values(metric, ascending=True, kind="stable").tail(top_n).copy()

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(10, max(6, len(chart_df) * 0.4 + 1)))

    y_positions = np.arange(len(chart_df))

    if show_group_label and "feature_group" in summary_df.columns:
        labels = []
        for feature in chart_df["feature"]:
            if feature.startswith("tfidf__word__"):
                labels.append("TF-IDF词项组")
            elif feature.startswith("tfidf__svd__"):
                labels.append(f"SVD成分 ({feature.split('__')[-1]})")
            elif feature.startswith("topic__"):
                topic_label = feature.replace("topic__", "主题")
                labels.append(topic_label)
            elif feature.startswith("meta__"):
                labels.append(feature.replace("meta__", "时间特征:"))
            elif feature.startswith("extra__"):
                labels.append(feature.replace("extra__", "文本特征:"))
            else:
                labels.append(feature)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=9)
    else:
        ax.set_yticks(y_positions)
        ax.set_yticklabels(chart_df["feature"].tolist(), fontsize=9)

    values = chart_df[metric].values
    bars = ax.barh(y_positions, values, color="steelblue", alpha=0.8)

    for bar, value in zip(bars, values, strict=True):
        width = bar.get_width()
        ax.text(
            width + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{float(width):.4f}',
            va='center',
            fontsize=8,
        )

    ax.set_xlabel(x_label, fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0, max(values) * 1.15)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


def export_tree_shap_summary(
    model: Any,
    X: Any,
    output_path: Path | str,
    max_display: int = 20,
) -> Path:
    """Export SHAP summary beeswarm plot.

    Args:
        model: Trained model
        X: Feature matrix
        output_path: Output path for the figure
        max_display: Maximum number of features to display

    Returns:
        Path to saved figure
    """
    _setup_chinese_font()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        booster = model.get_booster() if hasattr(model, 'get_booster') else model
    except Exception:
        booster = model

    try:
        explainer = shap.TreeExplainer(booster)
        shap_values = explainer.shap_values(X)

        fig = plt.gcf()
        shap.summary_plot(shap_values, X, show=False, max_display=max_display)
        plt.title("SHAP Summary", fontsize=12)
        plt.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"SHAP summary failed:\n{str(e)}",
                ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return output_path


def plot_feature_group_comparison(
    feature_group_df: pd.DataFrame,
    output_path: Path | str,
    title: str = "Feature Group Contribution",
    x_label: str = "Sum of Mean |SHAP|",
) -> Path:
    """Plot feature group comparison with topic information.

    Args:
        feature_group_df: Feature group summary DataFrame
        output_path: Output path for the figure
        title: Plot title
        x_label: X-axis label

    Returns:
        Path to saved figure
    """
    _setup_chinese_font()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chart_df = feature_group_df.sort_values("mean_abs_shap_sum", ascending=True, kind="stable").copy()

    group_labels = []
    for group in chart_df["feature_group"]:
        if group == "text_tfidf":
            group_labels.append("TF-IDF词项组")
        elif group == "text_svd":
            group_labels.append("SVD降维特征")
        elif group == "topic_features":
            group_labels.append("LDA主题特征")
        elif group.startswith("meta__"):
            group_labels.append(f"时间特征: {group.replace('meta__', '')}")
        elif group.startswith("extra__"):
            group_labels.append(f"文本特征: {group.replace('extra__', '')}")
        else:
            group_labels.append(group)

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(10, max(4, len(chart_df) * 0.5 + 1)))

    y_positions = np.arange(len(chart_df))
    values = chart_df["mean_abs_shap_sum"].values

    bars = ax.barh(y_positions, values, color="steelblue", alpha=0.8)

    for bar, value, label in zip(bars, values, group_labels, strict=True):
        width = bar.get_width()
        ax.text(
            width + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{float(value):.4f}',
            va='center',
            fontsize=9,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(group_labels, fontsize=10)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0, max(values) * 1.15)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


def get_topic_words_summary(
    topic_feature_names: list[str],
    topic_words: list[list[str]],
    n_top_words: int = 5,
) -> dict[str, str]:
    """Generate topic words summary for display.

    Args:
        topic_feature_names: List of topic feature names
        topic_words: List of topic words for each topic
        n_top_words: Number of top words to include

    Returns:
        Dictionary mapping topic feature name to topic description
    """
    summary = {}
    for i, name in enumerate(topic_feature_names):
        if i < len(topic_words) and topic_words[i]:
            top_words = topic_words[i][:n_top_words]
            summary[name] = f"{name} ({', '.join(top_words)})"
        else:
            summary[name] = name
    return summary


__all__ = [
    "aggregate_xgboost_shap_summary",
    "summarize_shap_feature_groups",
    "export_feature_importance_bar",
    "export_tree_shap_summary",
    "plot_feature_group_comparison",
    "get_topic_words_summary",
]
