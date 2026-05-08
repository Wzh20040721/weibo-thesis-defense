from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.features import (  # type: ignore[attr-defined]
    TFIDF_QUERY_KEYWORD_STOPWORDS,
    WordTextVectorizer,
    _extra_feature_frame,
    _prefiltered_token_lists,
    _sentiment_feature_frame,
)
from weibo_thesis.labeling import build_labels, split_dataset
from weibo_thesis.paths import project_paths

TABLE_OUTPUT_ORDER = [
    "chapter4_01_dataset_overview",
    "chapter4_02_year_distribution",
    "chapter4_03_label_distribution",
    "chapter4_04_engagement_descriptive_stats",
    "chapter4_05_text_structure_stats_by_label",
    "chapter4_06_binary_feature_rates_by_label",
    "chapter4_07_sentiment_stats_by_label",
    "chapter4_08_time_feature_hot_rate",
    "chapter4_09_feature_difference_tests",
    "chapter4_10_feature_correlation",
    "chapter4_11_top_tfidf_terms_hot_vs_nonhot",
    "chapter4_12_feature_group_summary",
    "chapter4_13_case_examples",
]

BINARY_FEATURES = ["has_link", "is_am", "is_weekend", "is_holiday"]
STRUCTURE_FEATURES = [
    "text_length",
    "question_count",
    "exclaim_count",
    "sentence_count",
    "avg_sentence_length",
    "punctuation_count",
    "punctuation_density",
    "mention_count",
    "topic_count",
    "digit_count",
    "token_count",
    "type_token_ratio",
    "ai_term_count",
    "positive_hint_count",
    "negative_hint_count",
]
SENTIMENT_FEATURES = [
    "sentiment_score",
    "sentiment_index_daily",
    "sentiment_index_monthly_mean",
]

# 按用户要求：相关性热图不含互动计数字段（comment/star/retweet）
HEATMAP_CORE_FEATURES = [
    "heat_score",
    "text_length",
    "topic_count",
    "ai_term_count",
    "sentiment_score",
    "token_count",
    "punctuation_density",
]


def _safe_float(value: Any, ndigits: int = 6) -> float | None:
    if value is None:
        return None
    if isinstance(value, (float, np.floating, int, np.integer)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return round(value, ndigits)
    return None


def _ensure_dirs(base_dir: Path) -> dict[str, Path]:
    tables = base_dir / "tables"
    figures = base_dir / "figures"
    logs = base_dir / "logs"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return {"base": base_dir, "tables": tables, "figures": figures, "logs": logs}


def _parse_cleaning_report_counts(cleaning_report_path: Path) -> tuple[int | None, int | None]:
    if not cleaning_report_path.exists():
        return None, None
    text = cleaning_report_path.read_text(encoding="utf-8", errors="ignore")
    original_match = re.search(r"Original record count:\s*([\d,]+)", text)
    cleaned_match = re.search(r"Cleaned record count:\s*([\d,]+)", text)
    original = int(original_match.group(1).replace(",", "")) if original_match else None
    cleaned = int(cleaned_match.group(1).replace(",", "")) if cleaned_match else None
    return original, cleaned


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _summary_stats(series: pd.Series) -> dict[str, float | None]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "mean": _safe_float(s.mean()),
        "std": _safe_float(s.std(ddof=1)),
        "min": _safe_float(s.min()),
        "p25": _safe_float(s.quantile(0.25)),
        "median": _safe_float(s.median()),
        "p75": _safe_float(s.quantile(0.75)),
        "p90": _safe_float(s.quantile(0.90)),
        "p95": _safe_float(s.quantile(0.95)),
        "p99": _safe_float(s.quantile(0.99)),
        "max": _safe_float(s.max()),
    }


def _cohen_d(x: pd.Series, y: pd.Series) -> float | None:
    x1 = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    y1 = pd.to_numeric(y, errors="coerce").dropna().to_numpy(dtype=float)
    if len(x1) < 2 or len(y1) < 2:
        return None
    var_x = np.var(x1, ddof=1)
    var_y = np.var(y1, ddof=1)
    pooled = ((len(x1) - 1) * var_x + (len(y1) - 1) * var_y) / (len(x1) + len(y1) - 2)
    if pooled <= 0 or not np.isfinite(pooled):
        return None
    return float((np.mean(x1) - np.mean(y1)) / math.sqrt(pooled))


def _cliffs_delta_from_u(u_stat: float, n_hot: int, n_nonhot: int) -> float | None:
    denom = n_hot * n_nonhot
    if denom <= 0:
        return None
    return float((2.0 * u_stat / denom) - 1.0)


def _binary_contingency(df: pd.DataFrame, feature: str) -> np.ndarray:
    hot = df["is_hot"].astype(int).to_numpy()
    feat = pd.to_numeric(df[feature], errors="coerce").fillna(0).astype(int).clip(0, 1).to_numpy()
    table = np.zeros((2, 2), dtype=int)
    for h, f in zip(hot, feat, strict=True):
        table[h, f] += 1
    return table


def _cramers_v(contingency: np.ndarray) -> float | None:
    total = contingency.sum()
    if total <= 0:
        return None
    chi2, _, _, _ = chi2_contingency(contingency)
    min_dim = min(contingency.shape) - 1
    if min_dim <= 0:
        return None
    return float(math.sqrt(chi2 / (total * min_dim)))


def _prepare_text_and_tfidf(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, Any, np.ndarray, list[str]]:
    raw_text = df.get("content_all", pd.Series("", index=df.index)).fillna("").astype(str)
    token_lists = _prefiltered_token_lists(raw_text)
    full_text = pd.Series((" ".join(tokens) for tokens in token_lists), index=df.index)

    lowered_stopwords = {item.lower() for item in TFIDF_QUERY_KEYWORD_STOPWORDS}
    tfidf_text = pd.Series(
        (
            " ".join(
                token
                for token in tokens
                if token not in TFIDF_QUERY_KEYWORD_STOPWORDS and token.lower() not in lowered_stopwords
            )
            for tokens in token_lists
        ),
        index=df.index,
    )

    vectorizer = WordTextVectorizer()
    x_text = vectorizer.fit_transform(tfidf_text)
    terms = [
        name.removeprefix("tfidf__word__")
        for name in vectorizer.get_feature_names_out().tolist()
        if name.startswith("tfidf__word__")
    ]
    return full_text, tfidf_text, vectorizer, x_text, terms


def _save_label_distribution(df: pd.DataFrame, path: Path) -> Path:
    counts = df["is_hot"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    bars = ax.bar(["非高热度", "高热度"], counts.values, color=["#7eaedb", "#f39c6b"])
    ax.set_title("高热度标签分布")
    ax.set_ylabel("样本数")
    for bar, value in zip(bars, counts.values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, float(value), f"{int(value):,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_year_distribution(year_df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(year_df["year"].astype(str), year_df["sample_count"], color="#5b8f29")
    ax.set_title("各年份样本量分布")
    ax.set_xlabel("年份")
    ax.set_ylabel("样本数")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_yearly_hot_rate(year_df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(year_df["year"], year_df["hot_rate"], marker="o", linewidth=2.0, color="#cf5c36")
    ax.set_title("各年份高热度占比趋势")
    ax.set_xlabel("年份")
    ax.set_ylabel("高热度占比")
    ax.set_ylim(0, max(0.25, float(year_df["hot_rate"].max()) * 1.15))
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_histogram(
    series: pd.Series,
    title: str,
    xlabel: str,
    path: Path,
    *,
    log_count: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.hist(pd.to_numeric(series, errors="coerce").dropna(), bins=80, color="#4a90a4", alpha=0.9)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("频数")
    if log_count:
        ax.set_yscale("log")
        ax.set_ylabel("频数（log）")
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_boxplot_by_label(
    df: pd.DataFrame,
    feature: str,
    title: str,
    ylabel: str,
    path: Path,
    *,
    log1p_for_plot: bool = False,
) -> Path:
    nonhot = pd.to_numeric(df.loc[df["is_hot"] == 0, feature], errors="coerce").dropna()
    hot = pd.to_numeric(df.loc[df["is_hot"] == 1, feature], errors="coerce").dropna()
    if log1p_for_plot:
        nonhot = np.log1p(nonhot)
        hot = np.log1p(hot)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.boxplot([nonhot, hot], tick_labels=["非高热度", "高热度"], showfliers=False, patch_artist=True)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_time_hot_rate_figure(time_rate_df: pd.DataFrame, path: Path) -> Path:
    dims = ["dayofweek", "is_am", "is_weekend", "is_holiday"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    axes = axes.flatten()
    for ax, dim in zip(axes, dims, strict=True):
        subset = time_rate_df[time_rate_df["dimension"] == dim].copy()
        subset = subset.sort_values("group_value")
        ax.bar(subset["group_value"].astype(str), subset["hot_rate"], color="#8a6fa8")
        ax.set_title(f"{dim} 分组高热度占比")
        ax.set_xlabel(dim)
        ax.set_ylabel("高热度占比")
        ax.set_ylim(0, max(0.25, float(subset["hot_rate"].max()) * 1.2))
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_top_terms_figure(df: pd.DataFrame, term_col: str, value_col: str, title: str, path: Path) -> Path:
    top_df = df.head(20).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(9.0, 7.2))
    ax.barh(top_df[term_col], top_df[value_col], color="#2d8f5d")
    ax.set_title(title)
    ax.set_xlabel("平均 TF-IDF")
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_corr_heatmap(
    df: pd.DataFrame,
    features: list[str],
    path: Path,
    *,
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> Path:
    corr_df = df[features].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(features)))
    ax.set_yticks(np.arange(len(features)))
    ax.set_xticklabels(features, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(features, fontsize=8)
    ax.set_title("核心数值特征 Spearman 相关系数热力图")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return path


def _sheet_name_from_table(table_name: str, used: set[str]) -> str:
    name = table_name.replace("chapter4_", "")
    if len(name) > 31:
        name = name[:31]
    base = name
    idx = 1
    while name in used:
        suffix = f"_{idx}"
        name = f"{base[:31 - len(suffix)]}{suffix}"
        idx += 1
    used.add(name)
    return name


def _write_tables_workbook(tables: OrderedDict[str, pd.DataFrame], workbook_path: Path) -> Path:
    used_sheet_names: set[str] = set()
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        for table_name, table_df in tables.items():
            sheet = _sheet_name_from_table(table_name, used_sheet_names)
            table_df.to_excel(writer, index=False, sheet_name=sheet)
    return workbook_path


def build_chapter4_assets(
    *,
    only_fig4_fig15: bool = False,
    only_fig15: bool = False,
    fig4_log_count: bool = False,
    fig15_vmin: float = -1.0,
    fig15_vmax: float = 1.0,
) -> dict[str, Any]:
    started = time.time()
    paths = project_paths()
    output_layout = _ensure_dirs(paths.root / "output" / "chapter4_analysis")
    tables_dir = output_layout["tables"]
    figures_dir = output_layout["figures"]
    logs_dir = output_layout["logs"]

    source_files = {
        "cleaned_data_csv": str(paths.raw_csv),
        "whole_pipeline_md": str(paths.root / "whole_pipline.md"),
        "data_module": str(paths.root / "代码" / "src" / "weibo_thesis" / "data.py"),
        "cleaning_module": str(paths.root / "代码" / "src" / "weibo_thesis" / "cleaning.py"),
        "labeling_module": str(paths.root / "代码" / "src" / "weibo_thesis" / "labeling.py"),
        "features_module": str(paths.root / "代码" / "src" / "weibo_thesis" / "features.py"),
        "time_features_module": str(paths.root / "代码" / "src" / "weibo_thesis" / "time_features.py"),
        "analysis_label_summary_csv": str(paths.root / "output" / "analysis" / "tables" / "label_summary.csv"),
        "analysis_run_log_json": str(paths.root / "output" / "analysis" / "logs" / "run_full_experiment_log.json"),
        "sentiment_non_daily_dir": str(
            paths.root / "数据" / "中文微博情感分析结果" / "中文微博情感分析结果（非日度）"
        ),
        "sentiment_daily_csv": str(paths.sentiment_daily_csv),
    }

    raw_df = load_raw_weibo_csv(paths.raw_csv)
    labeled_df, weights, threshold = build_labels(raw_df, selection_quantile=0.8, label_quantile=0.8)
    train_df, test_df = split_dataset(labeled_df, target_column="is_hot", test_size=0.2, random_state=42)

    raw_count_from_report, cleaned_count_from_report = _parse_cleaning_report_counts(
        paths.root / "数据" / "清洗后数据" / "cleaning_report.txt"
    )
    raw_sample_count = raw_count_from_report if raw_count_from_report is not None else int(len(raw_df))
    cleaned_sample_count = cleaned_count_from_report if cleaned_count_from_report is not None else int(len(raw_df))

    raw_text = labeled_df.get("content_all", pd.Series("", index=labeled_df.index)).fillna("").astype(str)
    token_lists = _prefiltered_token_lists(raw_text)
    full_text = pd.Series((" ".join(tokens) for tokens in token_lists), index=labeled_df.index)
    features_df = _extra_feature_frame(
        labeled_df,
        text=raw_text,
        tokenized_text=full_text,
    )
    sentiment_df = _sentiment_feature_frame(labeled_df, cache_root=None)

    enriched = labeled_df.copy()
    for col in features_df.columns:
        enriched[col] = features_df[col]
    for col in sentiment_df.columns:
        enriched[col] = sentiment_df[col]
    if "year" in enriched.columns:
        enriched["year"] = pd.to_numeric(enriched["year"], errors="coerce")
    if "month" in enriched.columns:
        enriched["month"] = pd.to_numeric(enriched["month"], errors="coerce")
    if "hour" in enriched.columns:
        enriched["hour"] = pd.to_numeric(enriched["hour"], errors="coerce")
    enriched["publish_time"] = pd.to_datetime(enriched.get("publish_time"), errors="coerce")

    if only_fig15:
        figure_path = _save_corr_heatmap(
            enriched,
            [f for f in HEATMAP_CORE_FEATURES if f in enriched.columns],
            figures_dir / "chapter4_fig_15_feature_correlation_heatmap.png",
            vmin=fig15_vmin,
            vmax=fig15_vmax,
        )
        log_payload = {
            "mode": "only_fig15",
            "inputs": source_files,
            "outputs": {"chapter4_fig_15_feature_correlation_heatmap": str(figure_path)},
            "params": {
                "fig15_vmin": fig15_vmin,
                "fig15_vmax": fig15_vmax,
                "heatmap_features": HEATMAP_CORE_FEATURES,
            },
            "runtime_seconds": round(time.time() - started, 3),
        }
        run_log_path = logs_dir / "build_chapter4_assets_log.json"
        run_log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== Chapter 4 figure-15 rebuild completed ===")
        print(f"- {figure_path}")
        return {"figure_path": figure_path, "log_path": run_log_path}

    if only_fig4_fig15:
        figure_paths: OrderedDict[str, Path] = OrderedDict()
        figure_paths["chapter4_fig_04_heat_score_histogram"] = _save_histogram(
            enriched["heat_score"],
            "heat_score 分布",
            "heat_score",
            figures_dir / "chapter4_fig_04_heat_score_histogram.png",
            log_count=fig4_log_count,
        )
        figure_paths["chapter4_fig_15_feature_correlation_heatmap"] = _save_corr_heatmap(
            enriched,
            [f for f in HEATMAP_CORE_FEATURES if f in enriched.columns],
            figures_dir / "chapter4_fig_15_feature_correlation_heatmap.png",
            vmin=fig15_vmin,
            vmax=fig15_vmax,
        )
        log_payload = {
            "mode": "only_fig4_fig15",
            "inputs": source_files,
            "outputs": {k: str(v) for k, v in figure_paths.items()},
            "params": {
                "fig4_log_count": fig4_log_count,
                "fig15_vmin": fig15_vmin,
                "fig15_vmax": fig15_vmax,
                "heatmap_features": HEATMAP_CORE_FEATURES,
            },
            "runtime_seconds": round(time.time() - started, 3),
        }
        run_log_path = logs_dir / "build_chapter4_assets_log.json"
        run_log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== Chapter 4 figures-only rebuild completed ===")
        for path in figure_paths.values():
            print(f"- {path}")
        return {
            "figure_paths": figure_paths,
            "log_path": run_log_path,
        }

    _, _, _, x_text, terms = _prepare_text_and_tfidf(labeled_df)

    start_time = enriched["publish_time"].min()
    end_time = enriched["publish_time"].max()
    year_min = int(pd.to_numeric(enriched["year"], errors="coerce").dropna().min())
    year_max = int(pd.to_numeric(enriched["year"], errors="coerce").dropna().max())
    selection_threshold = float(labeled_df.attrs.get("selection_threshold", np.nan))
    selection_quantile = float(labeled_df.attrs.get("selection_quantile", 0.8))
    label_quantile = float(labeled_df.attrs.get("label_quantile", 0.8))
    selection_rows = int(labeled_df.attrs.get("selection_subset_rows", 0))

    tables: OrderedDict[str, pd.DataFrame] = OrderedDict()

    table1_rows = [
        ("原始样本量", raw_sample_count),
        ("清洗后样本量", cleaned_sample_count),
        ("训练集样本量", int(len(train_df))),
        ("测试集样本量", int(len(test_df))),
        ("时间范围起点", start_time.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(start_time) else None),
        ("时间范围终点", end_time.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(end_time) else None),
        ("覆盖年份起点", year_min),
        ("覆盖年份终点", year_max),
        ("正类数量(is_hot=1)", int((enriched["is_hot"] == 1).sum())),
        ("负类数量(is_hot=0)", int((enriched["is_hot"] == 0).sum())),
        ("正类比例", _safe_float((enriched["is_hot"] == 1).mean())),
        ("comment 熵权", _safe_float(weights.get("comment_num"))),
        ("star 熵权", _safe_float(weights.get("star_num"))),
        ("retweet 熵权", _safe_float(weights.get("retweet_num"))),
        ("heat_score 阈值", _safe_float(threshold)),
        ("高互动校准阈值", _safe_float(selection_threshold)),
        ("高互动校准分位点", _safe_float(selection_quantile)),
        ("热度标签分位点", _safe_float(label_quantile)),
        ("高互动校准子集样本量", selection_rows),
    ]
    tables["chapter4_01_dataset_overview"] = pd.DataFrame(table1_rows, columns=["metric", "value"])

    year_df = (
        enriched.dropna(subset=["year"])
        .groupby(enriched["year"].astype(int), as_index=False)
        .agg(
            sample_count=("is_hot", "size"),
            hot_count=("is_hot", "sum"),
            hot_rate=("is_hot", "mean"),
            mean_comment_num=("comment_num", "mean"),
            mean_star_num=("star_num", "mean"),
            mean_retweet_num=("retweet_num", "mean"),
            mean_heat_score=("heat_score", "mean"),
        )
        .rename(columns={"year": "year"})
        .sort_values("year")
    )
    tables["chapter4_02_year_distribution"] = year_df

    label_rows: list[dict[str, Any]] = []
    for subset_name, subset_df in (
        ("overall", enriched),
        ("train", train_df),
        ("test", test_df),
    ):
        total = len(subset_df)
        counts = subset_df["is_hot"].value_counts().reindex([0, 1], fill_value=0)
        for label in [0, 1]:
            count = int(counts[label])
            label_rows.append(
                {
                    "subset": subset_name,
                    "is_hot": label,
                    "sample_count": count,
                    "ratio": _safe_float(count / total if total > 0 else np.nan),
                }
            )
    tables["chapter4_03_label_distribution"] = pd.DataFrame(label_rows)

    engagement_features = ["comment_num", "star_num", "retweet_num", "heat_score"]
    rows4: list[dict[str, Any]] = []
    for feature in engagement_features:
        for group_name, group_df in (
            ("overall", enriched),
            ("is_hot_0", enriched[enriched["is_hot"] == 0]),
            ("is_hot_1", enriched[enriched["is_hot"] == 1]),
        ):
            stats = _summary_stats(group_df[feature])
            rows4.append({"feature": feature, "group": group_name, **stats})
    tables["chapter4_04_engagement_descriptive_stats"] = pd.DataFrame(rows4)

    rows5: list[dict[str, Any]] = []
    hot_df = enriched[enriched["is_hot"] == 1]
    nonhot_df = enriched[enriched["is_hot"] == 0]
    for feature in STRUCTURE_FEATURES:
        overall_series = pd.to_numeric(enriched[feature], errors="coerce")
        hot_series = pd.to_numeric(hot_df[feature], errors="coerce")
        nonhot_series = pd.to_numeric(nonhot_df[feature], errors="coerce")
        rows5.append(
            {
                "feature": feature,
                "overall_mean": _safe_float(overall_series.mean()),
                "hot_mean": _safe_float(hot_series.mean()),
                "nonhot_mean": _safe_float(nonhot_series.mean()),
                "overall_median": _safe_float(overall_series.median()),
                "hot_median": _safe_float(hot_series.median()),
                "nonhot_median": _safe_float(nonhot_series.median()),
                "std": _safe_float(overall_series.std(ddof=1)),
                "p25": _safe_float(overall_series.quantile(0.25)),
                "p75": _safe_float(overall_series.quantile(0.75)),
            }
        )
    tables["chapter4_05_text_structure_stats_by_label"] = pd.DataFrame(rows5)

    rows6: list[dict[str, Any]] = []
    for feature in BINARY_FEATURES:
        full_rate = pd.to_numeric(enriched[feature], errors="coerce").fillna(0).clip(0, 1).mean()
        hot_rate = pd.to_numeric(hot_df[feature], errors="coerce").fillna(0).clip(0, 1).mean()
        nonhot_rate = pd.to_numeric(nonhot_df[feature], errors="coerce").fillna(0).clip(0, 1).mean()
        rows6.append(
            {
                "feature": feature,
                "overall_rate": _safe_float(full_rate),
                "hot_rate": _safe_float(hot_rate),
                "nonhot_rate": _safe_float(nonhot_rate),
                "hot_minus_nonhot": _safe_float(hot_rate - nonhot_rate),
            }
        )
    tables["chapter4_06_binary_feature_rates_by_label"] = pd.DataFrame(rows6)

    rows7: list[dict[str, Any]] = []
    for feature in SENTIMENT_FEATURES:
        for group_name, group_df in (
            ("overall", enriched),
            ("is_hot_1", hot_df),
            ("is_hot_0", nonhot_df),
        ):
            stats = _summary_stats(group_df[feature])
            rows7.append(
                {
                    "feature": feature,
                    "group": group_name,
                    "mean": stats["mean"],
                    "median": stats["median"],
                    "std": stats["std"],
                    "p25": stats["p25"],
                    "p75": stats["p75"],
                }
            )
    tables["chapter4_07_sentiment_stats_by_label"] = pd.DataFrame(rows7)

    rows8: list[dict[str, Any]] = []
    for dim in ["dayofweek", "is_am", "is_weekend", "is_holiday", "year", "month"]:
        dim_series = pd.to_numeric(enriched[dim], errors="coerce")
        temp = enriched.copy()
        temp["_dim_value"] = dim_series
        temp = temp.dropna(subset=["_dim_value"])
        if dim in {"dayofweek", "is_am", "is_weekend", "is_holiday", "year", "month"}:
            temp["_dim_value"] = temp["_dim_value"].astype(int)
        grouped = (
            temp.groupby("_dim_value", as_index=False)
            .agg(
                sample_count=("is_hot", "size"),
                hot_count=("is_hot", "sum"),
                hot_rate=("is_hot", "mean"),
                mean_heat_score=("heat_score", "mean"),
            )
            .sort_values("_dim_value")
        )
        for _, row in grouped.iterrows():
            rows8.append(
                {
                    "dimension": dim,
                    "group_value": int(row["_dim_value"])
                    if float(row["_dim_value"]).is_integer()
                    else _safe_float(row["_dim_value"]),
                    "sample_count": int(row["sample_count"]),
                    "hot_count": int(row["hot_count"]),
                    "hot_rate": _safe_float(row["hot_rate"]),
                    "mean_heat_score": _safe_float(row["mean_heat_score"]),
                }
            )
    table8_df = pd.DataFrame(rows8)
    tables["chapter4_08_time_feature_hot_rate"] = table8_df

    numeric_diff_features = [
        "comment_num",
        "star_num",
        "retweet_num",
        "heat_score",
        *STRUCTURE_FEATURES,
        *SENTIMENT_FEATURES,
        "dayofweek",
        "year",
        "month",
        "hour",
    ]
    rows9: list[dict[str, Any]] = []
    for feature in numeric_diff_features:
        hot_s = pd.to_numeric(hot_df[feature], errors="coerce").dropna()
        nonhot_s = pd.to_numeric(nonhot_df[feature], errors="coerce").dropna()
        if hot_s.empty or nonhot_s.empty:
            continue
        u_stat, p_value = mannwhitneyu(hot_s, nonhot_s, alternative="two-sided")
        cliffs_delta = _cliffs_delta_from_u(float(u_stat), len(hot_s), len(nonhot_s))
        cohen_d = _cohen_d(hot_s, nonhot_s)
        effect_size = cliffs_delta if cliffs_delta is not None else cohen_d
        effect_name = "Cliff_delta" if cliffs_delta is not None else "Cohen_d"
        rows9.append(
            {
                "feature": feature,
                "feature_type": "numeric",
                "hot_mean": _safe_float(hot_s.mean()),
                "nonhot_mean": _safe_float(nonhot_s.mean()),
                "test_name": "Mann-Whitney U",
                "statistic": _safe_float(u_stat),
                "p_value": float(p_value),
                "effect_size": _safe_float(effect_size),
                "effect_size_name": effect_name,
            }
        )

    for feature in BINARY_FEATURES:
        contingency = _binary_contingency(enriched, feature)
        chi2, p_value, _, _ = chi2_contingency(contingency)
        hot_rate = contingency[1, 1] / contingency[1].sum() if contingency[1].sum() > 0 else np.nan
        nonhot_rate = contingency[0, 1] / contingency[0].sum() if contingency[0].sum() > 0 else np.nan
        rows9.append(
            {
                "feature": feature,
                "feature_type": "binary",
                "hot_mean": _safe_float(hot_rate),
                "nonhot_mean": _safe_float(nonhot_rate),
                "test_name": "Chi-square",
                "statistic": _safe_float(chi2),
                "p_value": float(p_value),
                "effect_size": _safe_float((hot_rate - nonhot_rate) if np.isfinite(hot_rate - nonhot_rate) else np.nan),
                "effect_size_name": "risk_difference",
                "cramers_v": _safe_float(_cramers_v(contingency)),
            }
        )
    diff_table = pd.DataFrame(rows9)
    tables["chapter4_09_feature_difference_tests"] = diff_table

    corr_features = [
        *STRUCTURE_FEATURES,
        *SENTIMENT_FEATURES,
        "dayofweek",
        "year",
        "month",
        "hour",
        *BINARY_FEATURES,
        "comment_num",
        "star_num",
        "retweet_num",
    ]
    rows10: list[dict[str, Any]] = []
    for feature in corr_features:
        feature_series = pd.to_numeric(enriched[feature], errors="coerce")
        heat_series = pd.to_numeric(enriched["heat_score"], errors="coerce")
        label_series = pd.to_numeric(enriched["is_hot"], errors="coerce")
        heat_mask = feature_series.notna() & heat_series.notna()
        label_mask = feature_series.notna() & label_series.notna()
        corr_heat = spearmanr(feature_series[heat_mask], heat_series[heat_mask]).correlation if heat_mask.sum() > 2 else np.nan
        corr_label = spearmanr(feature_series[label_mask], label_series[label_mask]).correlation if label_mask.sum() > 2 else np.nan
        rows10.append(
            {
                "feature": feature,
                "corr_with_heat_score": _safe_float(corr_heat),
                "corr_with_is_hot": _safe_float(corr_label),
            }
        )
    corr_table = pd.DataFrame(rows10)
    tables["chapter4_10_feature_correlation"] = corr_table

    banned_terms = {"人工智能", "ai", "AI"}
    hot_mask = enriched["is_hot"].to_numpy(dtype=int) == 1
    x_hot = x_text[hot_mask]
    x_nonhot = x_text[~hot_mask]
    hot_mean = np.asarray(x_hot.mean(axis=0)).ravel()
    nonhot_mean = np.asarray(x_nonhot.mean(axis=0)).ravel()

    term_rows = []
    for idx, term in enumerate(terms):
        lower = term.lower()
        if term in banned_terms or lower in {"ai"} or "人工智能" in term:
            continue
        hm = float(hot_mean[idx])
        nhm = float(nonhot_mean[idx])
        term_rows.append(
            {
                "term": term,
                "hot_mean_tfidf": hm,
                "nonhot_mean_tfidf": nhm,
                "hot_minus_nonhot": hm - nhm,
                "log_odds_hot_vs_nonhot": float(np.log((hm + 1e-9) / (nhm + 1e-9))),
            }
        )
    term_df = pd.DataFrame(term_rows)
    hot_top = term_df.sort_values("hot_minus_nonhot", ascending=False).head(30).reset_index(drop=True)
    nonhot_top = term_df.sort_values("hot_minus_nonhot", ascending=True).head(30).reset_index(drop=True)
    table11 = pd.DataFrame(
        {
            "rank": range(1, 31),
            "hot_term": hot_top["term"],
            "hot_mean_tfidf": hot_top["hot_mean_tfidf"].round(6),
            "hot_log_odds": hot_top["log_odds_hot_vs_nonhot"].round(6),
            "nonhot_term": nonhot_top["term"],
            "nonhot_mean_tfidf": nonhot_top["nonhot_mean_tfidf"].round(6),
            "nonhot_log_odds": nonhot_top["log_odds_hot_vs_nonhot"].round(6),
        }
    )
    tables["chapter4_11_top_tfidf_terms_hot_vs_nonhot"] = table11

    feature_groups = {
        "时间特征组": ["dayofweek", "is_am", "is_weekend", "is_holiday", "year", "month", "hour"],
        "基础文本语义组": ["token_count", "type_token_ratio", "sentence_count", "avg_sentence_length"],
        "结构化文本特征组": [
            "text_length",
            "question_count",
            "exclaim_count",
            "punctuation_count",
            "punctuation_density",
            "mention_count",
            "topic_count",
            "digit_count",
            "has_link",
        ],
        "情绪特征组": SENTIMENT_FEATURES,
        "领域特征组": ["ai_term_count", "positive_hint_count", "negative_hint_count", "topic_count"],
    }
    sig_features = set(diff_table.loc[diff_table["p_value"] < 0.05, "feature"].astype(str).tolist())
    effect_map = (
        diff_table.set_index("feature")["effect_size"].to_dict()
        if not diff_table.empty
        else {}
    )
    corr_map = (
        corr_table.set_index("feature")["corr_with_heat_score"].to_dict()
        if not corr_table.empty
        else {}
    )
    rows12: list[dict[str, Any]] = []
    for group_name, group_features in feature_groups.items():
        existing = [f for f in group_features if f in enriched.columns]
        corr_vals = [abs(float(corr_map[f])) for f in existing if corr_map.get(f) is not None]
        effect_vals = [abs(float(effect_map[f])) for f in existing if effect_map.get(f) is not None]
        rows12.append(
            {
                "feature_group": group_name,
                "feature_count": len(existing),
                "abs_corr_mean_with_heat_score": _safe_float(np.mean(corr_vals) if corr_vals else np.nan),
                "significant_feature_count": int(sum(1 for f in existing if f in sig_features)),
                "avg_effect_size": _safe_float(np.mean(effect_vals) if effect_vals else np.nan),
            }
        )
    tables["chapter4_12_feature_group_summary"] = pd.DataFrame(rows12)

    id_col = "mblogid" if "mblogid" in enriched.columns else "mid"
    case_columns = [
        id_col,
        "publish_time",
        "content_all",
        "heat_score",
        "is_hot",
        "text_length",
        "topic_count",
        "ai_term_count",
        "sentiment_score",
    ]
    hot_cases = (
        enriched[enriched["is_hot"] == 1]
        .sort_values("heat_score", ascending=False)
        .head(10)
        .copy()
    )
    nonhot_cases = (
        enriched[enriched["is_hot"] == 0]
        .sort_values("heat_score", ascending=True)
        .head(10)
        .copy()
    )
    hot_cases["case_group"] = "hot"
    nonhot_cases["case_group"] = "nonhot"
    case_df = pd.concat([hot_cases, nonhot_cases], ignore_index=True)
    case_df["publish_time"] = pd.to_datetime(case_df["publish_time"], errors="coerce").dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    case_df["content_all"] = case_df["content_all"].fillna("").astype(str).str.slice(0, 180)
    tables["chapter4_13_case_examples"] = case_df[
        ["case_group", *case_columns]
    ].reset_index(drop=True)

    table_paths: OrderedDict[str, Path] = OrderedDict()
    for name in TABLE_OUTPUT_ORDER:
        table_paths[name] = _write_csv(tables[name], tables_dir / f"{name}.csv")

    workbook_path = _write_tables_workbook(tables, output_layout["base"] / "chapter4_tables.xlsx")

    figure_paths: OrderedDict[str, Path] = OrderedDict()
    figure_paths["chapter4_fig_01_label_distribution"] = _save_label_distribution(
        enriched, figures_dir / "chapter4_fig_01_label_distribution.png"
    )
    figure_paths["chapter4_fig_02_year_distribution"] = _save_year_distribution(
        year_df, figures_dir / "chapter4_fig_02_year_distribution.png"
    )
    figure_paths["chapter4_fig_03_yearly_hot_rate"] = _save_yearly_hot_rate(
        year_df, figures_dir / "chapter4_fig_03_yearly_hot_rate.png"
    )
    figure_paths["chapter4_fig_04_heat_score_histogram"] = _save_histogram(
        enriched["heat_score"],
        "heat_score 分布",
        "heat_score",
        figures_dir / "chapter4_fig_04_heat_score_histogram.png",
        log_count=fig4_log_count,
    )
    figure_paths["chapter4_fig_05_engagement_boxplot_comment"] = _save_boxplot_by_label(
        enriched,
        "comment_num",
        "comment_num 在高热度/非高热度中的分布（log1p，仅用于绘图）",
        "log1p(comment_num)",
        figures_dir / "chapter4_fig_05_engagement_boxplot_comment.png",
        log1p_for_plot=True,
    )
    figure_paths["chapter4_fig_06_engagement_boxplot_star"] = _save_boxplot_by_label(
        enriched,
        "star_num",
        "star_num 在高热度/非高热度中的分布（log1p，仅用于绘图）",
        "log1p(star_num)",
        figures_dir / "chapter4_fig_06_engagement_boxplot_star.png",
        log1p_for_plot=True,
    )
    figure_paths["chapter4_fig_07_engagement_boxplot_retweet"] = _save_boxplot_by_label(
        enriched,
        "retweet_num",
        "retweet_num 在高热度/非高热度中的分布（log1p，仅用于绘图）",
        "log1p(retweet_num)",
        figures_dir / "chapter4_fig_07_engagement_boxplot_retweet.png",
        log1p_for_plot=True,
    )
    figure_paths["chapter4_fig_08_text_length_by_label"] = _save_boxplot_by_label(
        enriched,
        "text_length",
        "text_length 在高热度/非高热度中的分布",
        "text_length",
        figures_dir / "chapter4_fig_08_text_length_by_label.png",
    )
    figure_paths["chapter4_fig_09_topic_count_by_label"] = _save_boxplot_by_label(
        enriched,
        "topic_count",
        "topic_count 在高热度/非高热度中的分布",
        "topic_count",
        figures_dir / "chapter4_fig_09_topic_count_by_label.png",
    )
    figure_paths["chapter4_fig_10_ai_term_count_by_label"] = _save_boxplot_by_label(
        enriched,
        "ai_term_count",
        "ai_term_count 在高热度/非高热度中的分布",
        "ai_term_count",
        figures_dir / "chapter4_fig_10_ai_term_count_by_label.png",
    )
    figure_paths["chapter4_fig_11_sentiment_score_by_label"] = _save_boxplot_by_label(
        enriched,
        "sentiment_score",
        "sentiment_score 在高热度/非高热度中的分布",
        "sentiment_score",
        figures_dir / "chapter4_fig_11_sentiment_score_by_label.png",
    )
    figure_paths["chapter4_fig_12_time_feature_hot_rate"] = _save_time_hot_rate_figure(
        table8_df, figures_dir / "chapter4_fig_12_time_feature_hot_rate.png"
    )
    figure_paths["chapter4_fig_13_top_tfidf_terms_hot"] = _save_top_terms_figure(
        hot_top,
        "term",
        "hot_mean_tfidf",
        "高热度帖子代表性 TF-IDF 词项（Top 20）",
        figures_dir / "chapter4_fig_13_top_tfidf_terms_hot.png",
    )
    figure_paths["chapter4_fig_14_top_tfidf_terms_nonhot"] = _save_top_terms_figure(
        nonhot_top,
        "term",
        "nonhot_mean_tfidf",
        "非高热度帖子代表性 TF-IDF 词项（Top 20）",
        figures_dir / "chapter4_fig_14_top_tfidf_terms_nonhot.png",
    )
    figure_paths["chapter4_fig_15_feature_correlation_heatmap"] = _save_corr_heatmap(
        enriched,
        [f for f in HEATMAP_CORE_FEATURES if f in enriched.columns],
        figures_dir / "chapter4_fig_15_feature_correlation_heatmap.png",
        vmin=fig15_vmin,
        vmax=fig15_vmax,
    )

    summary_md_path = output_layout["base"] / "chapter4_assets_summary.md"
    summary_lines = [
        "# 第4章数据资产包说明",
        "",
        "## 数据与口径",
        f"- 清洗后主数据：`{source_files['cleaned_data_csv']}`",
        "- 标签构建：`weibo_thesis.labeling.build_labels(selection_quantile=0.8, label_quantile=0.8)`（当前正式20%方案）",
        "- 特征构建：复用 `weibo_thesis.features.py` 当前逻辑（结构化特征、时间特征、情绪特征、TF-IDF查询词过滤）",
        "- 不使用 feature cache；本脚本所有特征均实时构建",
        "",
        "## 输出说明",
        f"- 表格目录：`{tables_dir}`（13份CSV）",
        f"- 图像目录：`{figures_dir}`（15张PNG）",
        f"- 汇总Excel：`{workbook_path}`",
        "",
        "## 统计与检验方法",
        "- 数值特征差异检验：Mann-Whitney U；效应量：Cliff's delta（若不可得则回退Cohen's d）",
        "- 二元特征差异检验：Chi-square；效应量主报 risk difference，并附 Cramér's V",
        "- 相关性：Spearman（分别对应 `heat_score` 与 `is_hot`）",
        "",
        "## 绘图说明",
        "- `chapter4_fig_05/06/07` 为处理强偏态分布，仅绘图时使用 `log1p`；统计表仍基于原始数值",
        "- 其余图未做 winsorize/clipping 进入统计结果",
        "",
        "## 第4章可直接引用的小节对应",
        "- 4.1 数据概况与标签分布：表01-03，图01-04",
        "- 4.2 热度与互动行为描述：表04，图05-07",
        "- 4.3 文本结构与领域特征：表05-06、11，图08-10、13-14",
        "- 4.4 情绪与时间特征：表07-08，图11-12",
        "- 4.5 特征与热度初步关系：表09-10、12，图15",
        "- 4.6 案例补充（可选）：表13",
    ]
    summary_md_path.write_text("\n".join(summary_lines).rstrip() + "\n", encoding="utf-8")

    run_seconds = time.time() - started
    log_payload = {
        "sample_counts": {
            "raw_sample_count": raw_sample_count,
            "cleaned_sample_count": cleaned_sample_count,
            "labeled_sample_count": int(len(labeled_df)),
            "train_sample_count": int(len(train_df)),
            "test_sample_count": int(len(test_df)),
        },
        "labeling": {
            "selection_quantile": selection_quantile,
            "selection_threshold": selection_threshold,
            "selection_subset_rows": selection_rows,
            "label_quantile": label_quantile,
            "label_threshold": float(threshold),
            "entropy_weights": {k: float(v) for k, v in weights.items()},
        },
        "inputs": source_files,
        "outputs": {
            "tables_csv": [str(path) for path in table_paths.values()],
            "figures_png": [str(path) for path in figure_paths.values()],
            "summary_md": str(summary_md_path),
            "tables_xlsx": str(workbook_path),
        },
        "runtime_seconds": round(run_seconds, 3),
        "key_parameters": {
            "difference_test_numeric": "Mann-Whitney U",
            "difference_test_binary": "Chi-square",
            "correlation_method": "Spearman",
            "tfidf_query_stopwords": sorted(TFIDF_QUERY_KEYWORD_STOPWORDS),
            "engagement_plot_transform": "log1p for figures only",
        },
    }
    run_log_path = logs_dir / "build_chapter4_assets_log.json"
    run_log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Chapter 4 assets build completed ===")
    print("Generated tables:")
    for path in table_paths.values():
        print(f"- {path}")
    print("Generated figures:")
    for path in figure_paths.values():
        print(f"- {path}")
    print("Best files for chapter writing:")
    print(f"- {summary_md_path}")
    print(f"- {workbook_path}")
    print(f"- {table_paths['chapter4_01_dataset_overview']}")
    print(f"- {table_paths['chapter4_04_engagement_descriptive_stats']}")
    print(f"- {table_paths['chapter4_09_feature_difference_tests']}")
    print(f"- {table_paths['chapter4_10_feature_correlation']}")
    print(f"- {table_paths['chapter4_11_top_tfidf_terms_hot_vs_nonhot']}")
    print(f"- {table_paths['chapter4_12_feature_group_summary']}")

    return {
        "table_paths": table_paths,
        "figure_paths": figure_paths,
        "summary_md_path": summary_md_path,
        "workbook_path": workbook_path,
        "log_path": run_log_path,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build chapter 4 analysis assets for thesis writing.")
    parser.add_argument(
        "--only-fig4-fig15",
        action="store_true",
        help="Only regenerate chapter4_fig_04 and chapter4_fig_15.",
    )
    parser.add_argument(
        "--only-fig15",
        action="store_true",
        help="Only regenerate chapter4_fig_15.",
    )
    parser.add_argument(
        "--fig4-log-count",
        action="store_true",
        help="Use log scale for histogram frequency axis in chapter4_fig_04.",
    )
    parser.add_argument(
        "--fig15-vmin",
        type=float,
        default=-1.0,
        help="Lower bound of heatmap color scale for chapter4_fig_15.",
    )
    parser.add_argument(
        "--fig15-vmax",
        type=float,
        default=1.0,
        help="Upper bound of heatmap color scale for chapter4_fig_15.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    build_chapter4_assets(
        only_fig4_fig15=args.only_fig4_fig15,
        only_fig15=args.only_fig15,
        fig4_log_count=args.fig4_log_count,
        fig15_vmin=args.fig15_vmin,
        fig15_vmax=args.fig15_vmax,
    )


if __name__ == "__main__":
    main()
