from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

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
from sklearn.metrics import auc, precision_recall_curve, roc_curve

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.explain import aggregate_xgboost_shap_summary, export_feature_importance_bar, summarize_shap_feature_groups, plot_feature_group_comparison
from weibo_thesis.features import _extra_feature_frame, build_feature_sets
from weibo_thesis.labeling import build_labels, split_dataset
from weibo_thesis.models import train_model_suite
from weibo_thesis.paths import project_paths
from weibo_thesis.plots import ensure_artifact_layout
from weibo_thesis.data import load_raw_weibo_csv


THESIS_FIGURE_NAMES = (
    "yearly_hot_rate.png",
    "text_length_distribution.png",
    "feature_gap_by_label.png",
    "model_roc_pr_curves.png",
    "model_c_shap_importance.png",
    "model_c_shap_probability_effect.png",
    "stability_multi_split_summary.png",
)

FEATURE_LABELS = {
    "text_length": "文本长度",
    "sentence_count": "句子数",
    "avg_sentence_length": "平均句长",
    "type_token_ratio": "词汇丰富度",
    "topic_count": "话题数",
    "exclaim_count": "感叹号数量",
    "question_count": "问号数量",
    "has_link": "是否含链接",
    "is_am": "上午发布",
    "is_weekend": "周末发布",
    "is_holiday": "节假日发布",
    "ai_term_count": "AI术语数",
    "positive_hint_count": "积极提示词数",
    "negative_hint_count": "消极提示词数",
    "punctuation_density": "标点密度",
    "punctuation_count": "标点数量",
    "digit_count": "数字数量",
    "token_count": "分词数量",
}


def _log(message: str) -> None:
    print(f"[generate_thesis_assets] {message}", flush=True)


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _pretty_feature_name(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("meta__"):
        return FEATURE_LABELS.get(name.removeprefix("meta__"), name.removeprefix("meta__"))
    if name.startswith("extra__"):
        return FEATURE_LABELS.get(name.removeprefix("extra__"), name.removeprefix("extra__"))
    if name.startswith("tfidf__word__"):
        return f"词项：{name.removeprefix('tfidf__word__')}"
    return name


def _safe_probability_scores(model, X) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("model.predict_proba must return a two-column probability matrix")
    return probabilities[:, 1]


def _save_yearly_hot_rate(labeled_df: pd.DataFrame, output_png: Path) -> Path | None:
    if "year" not in labeled_df.columns:
        return None

    trend = (
        labeled_df.groupby("year", dropna=False)["is_hot"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "hot_rate", "count": "post_count"})
        .reset_index()
    )
    trend = trend[trend["year"].notna()].copy()
    if trend.empty:
        return None

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8))
    ax1.plot(trend["year"], trend["hot_rate"], color="#bc4749", marker="o", linewidth=2)
    ax1.set_ylabel("高热度比例", color="#bc4749")
    ax1.set_xlabel("年份")
    ax1.tick_params(axis="y", labelcolor="#bc4749")
    ax1.set_ylim(0.0, min(1.0, max(0.05, float(trend["hot_rate"].max()) * 1.2)))

    ax2 = ax1.twinx()
    ax2.bar(trend["year"], trend["post_count"], alpha=0.25, color="#577590")
    ax2.set_ylabel("微博数量", color="#577590")
    ax2.tick_params(axis="y", labelcolor="#577590")

    fig.suptitle("样本年度高热度比例与样本规模")
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _build_descriptive_assets(labeled_df: pd.DataFrame, tables_dir: Path, figures_dir: Path) -> dict[str, Path]:
    feature_frame = _extra_feature_frame(labeled_df)
    analysis_df = pd.concat([labeled_df[["is_hot"]].reset_index(drop=True), feature_frame.reset_index(drop=True)], axis=1)

    focus_columns = [
        "text_length",
        "sentence_count",
        "avg_sentence_length",
        "type_token_ratio",
        "topic_count",
        "exclaim_count",
        "has_link",
        "is_am",
        "is_weekend",
        "is_holiday",
        "ai_term_count",
        "positive_hint_count",
        "negative_hint_count",
    ]

    descriptive_stats = (
        analysis_df.groupby("is_hot")[focus_columns]
        .agg(["mean", "median", "std"])
        .round(4)
    )
    descriptive_stats.columns = [
        f"{column}_{statistic}"
        for column, statistic in descriptive_stats.columns.to_flat_index()
    ]
    descriptive_stats = descriptive_stats.reset_index()

    hot_mean = analysis_df.loc[analysis_df["is_hot"] == 1, focus_columns].mean()
    cold_mean = analysis_df.loc[analysis_df["is_hot"] == 0, focus_columns].mean()
    pooled_std = analysis_df[focus_columns].std().replace(0.0, np.nan)
    feature_gap = pd.DataFrame(
        {
            "feature": focus_columns,
            "hot_mean": hot_mean.values,
            "cold_mean": cold_mean.values,
            "difference": (hot_mean - cold_mean).values,
            "standardized_gap": ((hot_mean - cold_mean) / pooled_std).replace([np.inf, -np.inf], np.nan).fillna(0.0).values,
        }
    ).sort_values("standardized_gap", key=lambda series: series.abs(), ascending=False, kind="stable")
    feature_gap["feature_label"] = feature_gap["feature"].map(_pretty_feature_name)

    time_summary = pd.DataFrame(
        {
            "feature": ["is_am", "is_weekend", "is_holiday", "has_link"],
            "hot_rate_with_feature": [
                float(analysis_df.loc[analysis_df["is_am"] == 1, "is_hot"].mean()),
                float(analysis_df.loc[analysis_df["is_weekend"] == 1, "is_hot"].mean()),
                float(analysis_df.loc[analysis_df["is_holiday"] == 1, "is_hot"].mean()),
                float(analysis_df.loc[analysis_df["has_link"] == 1, "is_hot"].mean()),
            ],
            "hot_rate_without_feature": [
                float(analysis_df.loc[analysis_df["is_am"] == 0, "is_hot"].mean()),
                float(analysis_df.loc[analysis_df["is_weekend"] == 0, "is_hot"].mean()),
                float(analysis_df.loc[analysis_df["is_holiday"] == 0, "is_hot"].mean()),
                float(analysis_df.loc[analysis_df["has_link"] == 0, "is_hot"].mean()),
            ],
        }
    )
    time_summary["difference"] = time_summary["hot_rate_with_feature"] - time_summary["hot_rate_without_feature"]
    time_summary["feature_label"] = time_summary["feature"].map(_pretty_feature_name)

    text_length_png = figures_dir / "text_length_distribution.png"
    text_length_cap = float(analysis_df["text_length"].quantile(0.99))
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.hist(
        analysis_df.loc[analysis_df["is_hot"] == 0, "text_length"].clip(upper=text_length_cap),
        bins=40,
        alpha=0.65,
        label="非高热度帖子",
        color="#94a3b8",
        density=True,
    )
    ax.hist(
        analysis_df.loc[analysis_df["is_hot"] == 1, "text_length"].clip(upper=text_length_cap),
        bins=40,
        alpha=0.55,
        label="高热度帖子",
        color="#f97316",
        density=True,
    )
    ax.set_title("不同热度帖子文本长度分布")
    ax.set_xlabel("文本长度（截断至 99% 分位）")
    ax.set_ylabel("密度")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(text_length_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    feature_gap_png = figures_dir / "feature_gap_by_label.png"
    chart_df = feature_gap.head(10).sort_values("standardized_gap", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    colors = ["#2563eb" if value >= 0 else "#dc2626" for value in chart_df["standardized_gap"]]
    ax.barh(chart_df["feature_label"], chart_df["standardized_gap"], color=colors)
    ax.axvline(0.0, color="#6b7280", linewidth=1.0, linestyle="--")
    ax.set_title("高热度与非高热度帖子的关键特征差异")
    ax.set_xlabel("标准化均值差（高热度 - 非高热度）")
    ax.set_ylabel("特征")
    fig.tight_layout()
    fig.savefig(feature_gap_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "descriptive_stats": _write_csv(descriptive_stats, tables_dir / "descriptive_group_stats.csv"),
        "feature_gap": _write_csv(feature_gap.reset_index(drop=True), tables_dir / "descriptive_feature_gap.csv"),
        "time_summary": _write_csv(time_summary, tables_dir / "time_feature_summary.csv"),
        "text_length_distribution": text_length_png,
        "feature_gap_figure": feature_gap_png,
    }


def _build_curve_assets(trained_models: dict, test_pack, y_test: pd.Series, tables_dir: Path, figures_dir: Path) -> dict[str, Path]:
    colors = {"A": "#64748b", "B": "#2563eb", "C": "#ea580c"}
    rows: list[dict[str, float | str]] = []
    positive_rate = float(np.asarray(y_test).mean())

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    roc_ax, pr_ax = axes

    for model_id in ("A", "B", "C"):
        trained = trained_models[model_id]
        X_test = test_pack.X_ab if trained.feature_set == "A+B" else test_pack.X_a
        scores = _safe_probability_scores(trained.estimator, X_test)

        fpr, tpr, _ = roc_curve(y_test, scores)
        precision, recall, _ = precision_recall_curve(y_test, scores)
        roc_auc = auc(fpr, tpr)
        pr_auc = auc(recall, precision)

        roc_ax.plot(fpr, tpr, label=f"{model_id} (AUC={roc_auc:.3f})", color=colors[model_id], linewidth=2)
        pr_ax.plot(recall, precision, label=f"{model_id} (AUC={pr_auc:.3f})", color=colors[model_id], linewidth=2)

        rows.extend(
            {"model_id": model_id, "curve": "roc", "x": float(x), "y": float(y)}
            for x, y in zip(fpr, tpr, strict=True)
        )
        rows.extend(
            {"model_id": model_id, "curve": "pr", "x": float(x), "y": float(y)}
            for x, y in zip(recall, precision, strict=True)
        )

    roc_ax.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=1)
    roc_ax.set_title("ROC 曲线比较")
    roc_ax.set_xlabel("假正例率")
    roc_ax.set_ylabel("真正例率")
    roc_ax.legend(frameon=False, loc="lower right")

    pr_ax.axhline(positive_rate, color="#9ca3af", linestyle="--", linewidth=1)
    pr_ax.set_title("PR 曲线比较")
    pr_ax.set_xlabel("召回率")
    pr_ax.set_ylabel("精确率")
    pr_ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    curve_png = figures_dir / "model_roc_pr_curves.png"
    fig.savefig(curve_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    curve_points_path = _write_csv(pd.DataFrame(rows), tables_dir / "model_curve_points.csv")
    return {
        "curve_points": curve_points_path,
        "curve_figure": curve_png,
    }


def _build_shap_assets(trained_models: dict, train_pack, train_df: pd.DataFrame, tables_dir: Path, figures_dir: Path) -> dict[str, Path]:
    model_c = trained_models["C"].estimator
    summary = aggregate_xgboost_shap_summary(
        model_c,
        train_pack.X_ab,
        train_pack.feature_names_ab,
        labels=train_df["is_hot"],
        chunk_size=4096,
    )
    summary["feature_label"] = summary["feature"].map(_pretty_feature_name)

    full_summary_path = _write_csv(summary, tables_dir / "model_c_shap_full_summary.csv")
    top_summary_path = _write_csv(summary.head(15), tables_dir / "model_c_shap_top_features.csv")

    importance_png = export_feature_importance_bar(
        summary.assign(feature=summary["feature_label"]),
        figures_dir / "model_c_shap_importance.png",
        metric="mean_abs_shap",
        top_n=15,
        title="模型 C 全训练集 SHAP 重要性（Top 15）",
        x_label="平均绝对 SHAP 值",
        show_group_label=True,
    )

    feature_group_df = summarize_shap_feature_groups(summary, tfidf_aggregate=True)
    feature_group_path = _write_csv(feature_group_df, tables_dir / "model_c_shap_feature_group_summary.csv")
    feature_group_png = plot_feature_group_comparison(
        feature_group_df,
        figures_dir / "model_c_shap_feature_group_importance.png",
        title="模型 C 特征组贡献（TF-IDF聚合）",
        x_label="SHAP值总和",
    )

    probability_png = figures_dir / "model_c_shap_probability_effect.png"
    chart_df = summary.head(12).copy().sort_values("mean_probability_delta_hot", ascending=True, kind="stable")
    y_positions = np.arange(len(chart_df))
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.barh(
        y_positions - 0.18,
        chart_df["mean_probability_delta_hot"],
        height=0.34,
        color="#2563eb",
        label="高热度样本中的平均概率贡献",
    )
    ax.barh(
        y_positions + 0.18,
        chart_df["mean_probability_delta_cold"],
        height=0.34,
        color="#dc2626",
        label="非高热度样本中的平均概率贡献",
    )
    ax.axvline(0.0, color="#6b7280", linewidth=1.0, linestyle="--")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(chart_df["feature_label"])
    ax.set_title("模型 C SHAP 对正样本概率的方向性影响")
    ax.set_xlabel("平均概率变化（保留特征预测概率 - 去除该特征预测概率）")
    ax.set_ylabel("特征")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(probability_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "shap_full_summary": full_summary_path,
        "shap_top_summary": top_summary_path,
        "shap_importance_figure": importance_png,
        "shap_feature_group_summary": feature_group_path,
        "shap_feature_group_figure": feature_group_png,
        "shap_probability_figure": probability_png,
    }


def _copy_figures_to_thesis(figures_dir: Path, thesis_dir: Path) -> list[Path]:
    thesis_figures_dir = thesis_dir / "figures"
    thesis_figures_dir.mkdir(parents=True, exist_ok=True)

    copied_paths: list[Path] = []
    for figure_name in THESIS_FIGURE_NAMES:
        source = figures_dir / figure_name
        if not source.exists():
            continue
        target = thesis_figures_dir / figure_name
        shutil.copy2(source, target)
        copied_paths.append(target)
    return copied_paths


def _write_asset_report(report_path: Path, asset_paths: dict[str, Path], copied_paths: list[Path], run_seconds: float) -> Path:
    lines = [
        "# Thesis Asset Generation Report",
        "",
        f"- Runtime seconds: {run_seconds:.2f}",
        "",
        "## Generated Assets",
        "",
    ]
    for key, path in asset_paths.items():
        lines.append(f"- {key}: `{path}`")

    lines.extend(["", "## Copied Thesis Figures", ""])
    for path in copied_paths:
        lines.append(f"- `{path}`")

    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


def main() -> dict[str, str]:
    started = time.time()
    paths = project_paths()
    layout = ensure_artifact_layout(paths.output_dir)
    tables_dir = layout["tables_dir"]
    figures_dir = layout["figures_dir"]

    _log(f"Loading dataset from {paths.raw_csv}")
    raw_df = load_raw_weibo_csv(paths.raw_csv)

    _log("Building labels with the high-interaction entropy-weighting strategy")
    labeled_df, _, _ = build_labels(raw_df, selection_quantile=0.8, label_quantile=0.8)
    train_df, test_df = split_dataset(labeled_df, target_column="is_hot", test_size=0.2, random_state=42)

    _log("Generating descriptive tables and figures")
    descriptive_assets = _build_descriptive_assets(labeled_df, tables_dir, figures_dir)

    _log("Rebuilding train/test feature matrices from cache-aware pipelines")
    train_pack = build_feature_sets(
        train_df,
        fit=True,
        cache_dir=paths.feature_cache_dir,
        cache_key="thesis_assets_train",
    )
    test_pack = build_feature_sets(
        test_df,
        fit=False,
        vectorizer=train_pack.vectorizer,
        cache_dir=paths.feature_cache_dir,
        cache_key="thesis_assets_test",
    )

    _log("Training main models A/B/C for thesis figures")
    trained_models = train_model_suite(train_pack, train_df["is_hot"], include=("A", "B", "C"))

    _log("Exporting ROC and PR comparison curves")
    curve_assets = _build_curve_assets(trained_models, test_pack, test_df["is_hot"], tables_dir, figures_dir)

    _log("Computing full-training-set SHAP summaries for model C")
    shap_assets = _build_shap_assets(trained_models, train_pack, train_df, tables_dir, figures_dir)

    _log("Refreshing yearly hot-rate figure and copying thesis figures")
    yearly_hot_rate_path = _save_yearly_hot_rate(labeled_df, figures_dir / "yearly_hot_rate.png")
    asset_paths: dict[str, Path] = {}
    asset_paths.update(descriptive_assets)
    asset_paths.update(curve_assets)
    asset_paths.update(shap_assets)
    if yearly_hot_rate_path is not None:
        asset_paths["yearly_hot_rate"] = yearly_hot_rate_path

    copied_paths = _copy_figures_to_thesis(figures_dir, paths.thesis_dir)
    report_path = _write_asset_report(
        tables_dir / "thesis_asset_report.md",
        asset_paths,
        copied_paths,
        run_seconds=time.time() - started,
    )
    asset_paths["asset_report"] = report_path

    _log("Finished thesis asset generation")
    return {key: str(path) for key, path in asset_paths.items()}


if __name__ == "__main__":
    main()
