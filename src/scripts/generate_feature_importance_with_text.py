"""生成带说明文字的特征重要性图

所有说明文字直接显示在图片上。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from weibo_thesis.explain import (
    summarize_shap_feature_groups,
    plot_feature_group_comparison,
    export_feature_importance_bar,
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
}

TOPIC_EXPLANATION = """
【Topic特征说明】
• topic__top_topic_idx: 主导Topic索引(0-14)
  表示帖子最可能属于哪个Topic
• topic__entropy: Topic分布熵
  值越大表示内容主题越分散
"""

TFIDF_EXPLANATION = """
【TF-IDF特征说明】
• TF-IDF词项权重
  表示词项在帖子中的重要程度
  已聚合成一组显示
"""


def _pretty_feature_name(name: str) -> str:
    """将特征名转换为可读的中文标签"""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("meta__"):
        return FEATURE_LABELS.get(name.removeprefix("meta__"), name.removeprefix("meta__"))
    if name.startswith("extra__"):
        return FEATURE_LABELS.get(name.removeprefix("extra__"), name.removeprefix("extra__"))
    if name.startswith("tfidf__word__"):
        return f"TF-IDF词项组"
    if name.startswith("topic__"):
        if "entropy" in name:
            return "主题分布熵"
        if "top_topic_idx" in name:
            return "主导主题索引"
        if "is_" in name:
            return name.replace("topic__is_", "属于主题:")
        return name.replace("topic__", "主题:")
    return name


def _setup_chinese_font():
    """Setup matplotlib for Chinese font support."""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def _add_text_box(ax: Axes, text: str, location: str = "bottom-left"):
    """在图表上添加说明文字框"""
    if location == "bottom-left":
        x, y = 0.02, 0.02
        ha, va = 'left', 'bottom'
    elif location == "bottom-right":
        x, y = 0.98, 0.02
        ha, va = 'right', 'bottom'
    elif location == "top-left":
        x, y = 0.02, 0.98
        ha, va = 'left', 'top'
    else:  # top-right
        x, y = 0.98, 0.98
        ha, va = 'right', 'top'

    props = dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9)
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment=va,
        horizontalalignment=ha,
        bbox=props,
        family='monospace',
    )


def plot_feature_group_with_explanation(
    feature_group_df: pd.DataFrame,
    output_path: Path,
    title: str = "Feature Group Importance",
    x_label: str = "Sum of Mean |SHAP|",
    explanation: str = "",
) -> Path:
    """绘制特征组重要性图（带说明）"""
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
            group_labels.append("Topic主题特征")
        elif group.startswith("meta__"):
            group_labels.append(f"时间特征: {group.replace('meta__', '')}")
        elif group.startswith("extra__"):
            group_labels.append(f"文本特征: {group.replace('extra__', '')}")
        else:
            group_labels.append(group)

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(12, max(6, len(chart_df) * 0.5 + 2)))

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
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0, max(values) * 1.2)

    if explanation:
        _add_text_box(ax, explanation, "bottom-left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


def export_feature_importance_with_explanation(
    summary_df: pd.DataFrame,
    output_path: Path,
    metric: str = "mean_abs_shap",
    top_n: int = 20,
    title: str = "Feature Importance",
    x_label: str = "Mean |SHAP|",
    explanation: str = "",
) -> Path:
    """绘制特征重要性条形图（带说明）"""
    _setup_chinese_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if metric not in summary_df.columns:
        metric = "mean_abs_shap_sum" if "mean_abs_shap_sum" in summary_df.columns else "mean_abs_shap"

    chart_df = summary_df.sort_values(metric, ascending=True, kind="stable").tail(top_n).copy()

    if "feature_label" not in chart_df.columns:
        chart_df["feature_label"] = chart_df["feature"].apply(_pretty_feature_name)

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(12, max(6, len(chart_df) * 0.4 + 2)))

    y_positions = np.arange(len(chart_df))
    values = chart_df[metric].values

    bars = ax.barh(y_positions, values, color="steelblue", alpha=0.8)

    for bar, value in zip(bars, values, strict=True):
        width = bar.get_width()
        ax.text(
            width + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{float(value):.4f}',
            va='center',
            fontsize=8,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(chart_df["feature_label"].tolist()[::-1], fontsize=9)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0, max(values) * 1.2)

    if explanation:
        _add_text_box(ax, explanation, "bottom-left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


def generate_4_feature_importance_plots(
    summary_df: pd.DataFrame,
    output_dir: Path,
    model_name: str = "Model C",
    topic_words: dict[int, list[str]] | None = None,
) -> dict[str, Path]:
    """生成4张特征重要性图（带说明）

    Args:
        summary_df: SHAP summary DataFrame
        output_dir: 输出目录
        model_name: 模型名称
        topic_words: Topic关键词字典 {topic_idx: [word1, word2, ...]}

    Returns:
        dict: 各图的保存路径
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 生成Topic说明
    topic_explanation = _generate_topic_explanation(topic_words)

    # 创建特征组汇总
    feature_group_df = summarize_shap_feature_groups(summary_df, tfidf_aggregate=True)

    # 图1: 有TF-IDF（作为一组）+ 有Topic（作为一组）+ 说明
    fig1_path = output_dir / "feature_importance_with_tfidf_and_topic.png"
    plot_feature_group_with_explanation(
        feature_group_df,
        fig1_path,
        title=f"{model_name} 特征组贡献（TF-IDF+Topic聚合）",
        x_label="SHAP值总和",
        explanation=topic_explanation + TFIDF_EXPLANATION,
    )

    # 图2: 没有TF-IDF和Topic
    non_text_df = summary_df[
        ~summary_df["feature"].str.startswith("tfidf__") &
        ~summary_df["feature"].str.startswith("topic__")
    ].copy()
    if len(non_text_df) > 0:
        non_text_df["feature_label"] = non_text_df["feature"].apply(_pretty_feature_name)
        fig2_path = output_dir / "feature_importance_without_text.png"
        basic_explanation = "【基础特征说明】\n仅展示文本长度、时间、\n标点等结构化特征的重要性。"
        export_feature_importance_with_explanation(
            non_text_df,
            fig2_path,
            metric="mean_abs_shap",
            top_n=min(20, len(non_text_df)),
            title=f"{model_name} 特征重要性（无TF-IDF和Topic）",
            x_label="平均绝对SHAP值",
            explanation=basic_explanation,
        )
    else:
        fig2_path = None

    # 图3: 只有TF-IDF
    tfidf_df = summary_df[
        summary_df["feature"].str.startswith("tfidf__")
    ].copy()
    if len(tfidf_df) > 0:
        tfidf_df["feature_label"] = tfidf_df["feature"].apply(_pretty_feature_name)
        fig3_path = output_dir / "feature_importance_only_tfidf.png"
        export_feature_importance_with_explanation(
            tfidf_df,
            fig3_path,
            metric="mean_abs_shap",
            top_n=min(30, len(tfidf_df)),
            title=f"{model_name} TF-IDF词项重要性",
            x_label="平均绝对SHAP值",
            explanation=TFIDF_EXPLANATION,
        )
    else:
        fig3_path = None

    # 图4: 只有Topic（带详细说明）
    topic_df = summary_df[
        summary_df["feature"].str.startswith("topic__")
    ].copy()
    if len(topic_df) > 0:
        topic_df["feature_label"] = topic_df["feature"].apply(_pretty_feature_name)
        fig4_path = output_dir / "feature_importance_only_topic.png"
        export_feature_importance_with_explanation(
            topic_df,
            fig4_path,
            metric="mean_abs_shap",
            top_n=min(20, len(topic_df)),
            title=f"{model_name} Topic特征重要性",
            x_label="平均绝对SHAP值",
            explanation=topic_explanation,
        )
    else:
        fig4_path = None

    return {
        "fig1_with_tfidf_and_topic": fig1_path,
        "fig2_without_text": fig2_path,
        "fig3_only_tfidf": fig3_path,
        "fig4_only_topic": fig4_path,
    }


def _generate_topic_explanation(topic_words: dict[int, list[str]] | None = None) -> str:
    """生成Topic说明文字"""
    explanation = """【Topic特征说明】
───────────────────────────────────
• topic__top_topic_idx: 主导Topic索引
  取值0-14，表示帖子最可能属于
  哪个Topic。索引仅代表编号，
  需结合各Topic关键词理解语义。

• topic__entropy: Topic分布熵
  值越小→主题集中
  值越大→主题分散
───────────────────────────────────"""

    if topic_words:
        explanation += "\n各Topic关键词:\n"
        for idx, words in sorted(topic_words.items())[:5]:  # 只显示前5个
            explanation += f"  T{idx}: {', '.join(words[:3])}\n"
        explanation += "  ..."

    return explanation


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="生成带说明的特征重要性图")
    parser.add_argument("--input", required=True, help="SHAP summary CSV文件路径")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--model", default="Model C", help="模型名称")
    parser.add_argument("--topic-words", help="Topic关键词JSON文件路径（可选）")

    args = parser.parse_args()

    # 读取SHAP summary
    summary_df = pd.read_csv(args.input)

    # 读取Topic关键词（如果提供）
    topic_words = None
    if args.topic_words and Path(args.topic_words).exists():
        import json
        with open(args.topic_words, 'r', encoding='utf-8') as f:
            topic_words = json.load(f)

    # 生成4张图
    paths = generate_4_feature_importance_plots(
        summary_df,
        Path(args.output),
        args.model,
        topic_words,
    )

    print("生成的图：")
    for name, path in paths.items():
        if path:
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
