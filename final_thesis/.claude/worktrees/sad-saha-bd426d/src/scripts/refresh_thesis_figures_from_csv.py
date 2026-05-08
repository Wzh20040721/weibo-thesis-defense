from __future__ import annotations

import shutil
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


def _pretty_feature_name(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("meta__"):
        key = name.removeprefix("meta__")
        return FEATURE_LABELS.get(key, key)
    if name.startswith("extra__"):
        key = name.removeprefix("extra__")
        return FEATURE_LABELS.get(key, key)
    if name.startswith("tfidf__word__"):
        return f"词项：{name.removeprefix('tfidf__word__')}"
    return name


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    tables_dir = root / "output" / "analysis" / "tables"
    figures_dir = root / "output" / "analysis" / "figures"
    thesis_figures_dir = root / "论文" / "figures"
    thesis_figures_dir.mkdir(parents=True, exist_ok=True)

    shap_df = pd.read_csv(tables_dir / "model_c_shap_full_summary.csv")
    shap_df["feature_label"] = shap_df["feature"].map(_pretty_feature_name)
    shap_df.to_csv(tables_dir / "model_c_shap_full_summary.csv", index=False, encoding="utf-8-sig")
    shap_df.head(15).to_csv(tables_dir / "model_c_shap_top_features.csv", index=False, encoding="utf-8-sig")

    chart_df = shap_df.head(15).sort_values("mean_abs_shap", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8.2, max(4.6, 0.42 * len(chart_df) + 1.8)))
    ax.barh(chart_df["feature_label"], chart_df["mean_abs_shap"], color="#2a6f97")
    ax.set_title("模型 C 全训练集 SHAP 重要性")
    ax.set_xlabel("平均绝对 SHAP 值")
    ax.set_ylabel("特征")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_c_shap_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    chart_df = shap_df.head(12).sort_values("mean_probability_delta_hot", ascending=True, kind="stable")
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
    fig.savefig(figures_dir / "model_c_shap_probability_effect.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    feature_gap = pd.read_csv(tables_dir / "descriptive_feature_gap.csv")
    feature_gap["feature_label"] = feature_gap["feature"].map(_pretty_feature_name)
    feature_gap.to_csv(tables_dir / "descriptive_feature_gap.csv", index=False, encoding="utf-8-sig")
    chart_df = feature_gap.head(10).sort_values("standardized_gap", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    colors = ["#2563eb" if value >= 0 else "#dc2626" for value in chart_df["standardized_gap"]]
    ax.barh(chart_df["feature_label"], chart_df["standardized_gap"], color=colors)
    ax.axvline(0.0, color="#6b7280", linewidth=1.0, linestyle="--")
    ax.set_title("高热度与非高热度帖子的关键特征差异")
    ax.set_xlabel("标准化均值差（高热度 - 非高热度）")
    ax.set_ylabel("特征")
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_gap_by_label.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    time_summary = pd.read_csv(tables_dir / "time_feature_summary.csv")
    time_summary["feature_label"] = time_summary["feature"].map(_pretty_feature_name)
    time_summary.to_csv(tables_dir / "time_feature_summary.csv", index=False, encoding="utf-8-sig")

    for file_name in (
        "model_c_shap_importance.png",
        "model_c_shap_probability_effect.png",
        "feature_gap_by_label.png",
        "stability_multi_split_summary.png",
        "test_f1_scores_extra_models.png",
        "test_roc_auc_scores_extra_models.png",
        "test_pr_auc_scores_extra_models.png",
        "pr_curve_comparison.png",
    ):
        source = figures_dir / file_name
        if source.exists():
            shutil.copy2(source, thesis_figures_dir / file_name)


if __name__ == "__main__":
    main()
