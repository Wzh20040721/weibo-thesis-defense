"""生成带说明的特征重要性图的脚本

这个版本会为每张图添加详细的说明文字，帮助理解特征含义。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
- topic__top_topic_idx: 主导Topic索引（0-14），表示帖子最可能属于哪个Topic
  * 例如：topic__top_topic_idx=3 表示该帖子最可能属于Topic 3
  * Topic编号基于LDA模型自动分配，需要查看各Topic的关键词来理解其语义
- topic__entropy: Topic分布熵，表示帖子Topic分布的均匀程度
  * 值越大表示帖子内容越多样，值越小表示主题越集中
"""

TFIDF_EXPLANATION = """
【TF-IDF特征说明】
- TF-IDF词项组: 帖子文本中各词项的TF-IDF权重
  * 表示词项在当前帖子中的重要程度，相对于整个语料库
  * 权重越高说明该词项对区分帖子越有贡献
  * 已聚合成一组显示，避免图表过于拥挤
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


def generate_explained_feature_importance_plots(
    summary_df: pd.DataFrame,
    output_dir: Path,
    model_name: str = "Model C",
    topic_words: dict[int, list[str]] | None = None,
) -> dict[str, Path]:
    """生成带说明的特征重要性图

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

    # 创建特征组汇总
    feature_group_df = summarize_shap_feature_groups(summary_df, tfidf_aggregate=True)

    # 生成Topic说明
    topic_explanation = _generate_topic_explanation(topic_words)

    # 图1: 有TF-IDF（作为一组）+ 有Topic（作为一组）+ 说明
    fig1_path = output_dir / "feature_importance_with_tfidf_and_topic.png"
    plot_feature_group_comparison(
        feature_group_df,
        fig1_path,
        title=f"{model_name} 特征组贡献（TF-IDF+Topic聚合）",
        x_label="SHAP值总和",
    )
    _add_explanation_to_image(fig1_path, topic_explanation + TFIDF_EXPLANATION)

    # 图2: 没有TF-IDF和Topic
    non_text_df = summary_df[
        ~summary_df["feature"].str.startswith("tfidf__") &
        ~summary_df["feature"].str.startswith("topic__")
    ].copy()
    if len(non_text_df) > 0:
        non_text_df["feature_label"] = non_text_df["feature"].apply(_pretty_feature_name)
        fig2_path = output_dir / "feature_importance_without_text.png"
        export_feature_importance_bar(
            non_text_df,
            fig2_path,
            metric="mean_abs_shap",
            top_n=min(20, len(non_text_df)),
            title=f"{model_name} 特征重要性（无TF-IDF和Topic）",
            x_label="平均绝对SHAP值",
            show_group_label=True,
        )
        _add_explanation_to_image(fig2_path, "【基础特征说明】\n仅展示文本长度、时间、标点等结构化特征的重要性。")
    else:
        fig2_path = None

    # 图3: 只有TF-IDF
    tfidf_df = summary_df[
        summary_df["feature"].str.startswith("tfidf__")
    ].copy()
    if len(tfidf_df) > 0:
        tfidf_df["feature_label"] = tfidf_df["feature"].apply(_pretty_feature_name)
        fig3_path = output_dir / "feature_importance_only_tfidf.png"
        export_feature_importance_bar(
            tfidf_df,
            fig3_path,
            metric="mean_abs_shap",
            top_n=min(30, len(tfidf_df)),
            title=f"{model_name} TF-IDF词项重要性",
            x_label="平均绝对SHAP值",
            show_group_label=True,
        )
        _add_explanation_to_image(fig3_path, TFIDF_EXPLANATION)
    else:
        fig3_path = None

    # 图4: 只有Topic（带详细说明）
    topic_df = summary_df[
        summary_df["feature"].str.startswith("topic__")
    ].copy()
    if len(topic_df) > 0:
        topic_df["feature_label"] = topic_df["feature"].apply(_pretty_feature_name)
        fig4_path = output_dir / "feature_importance_only_topic.png"
        export_feature_importance_bar(
            topic_df,
            fig4_path,
            metric="mean_abs_shap",
            top_n=min(20, len(topic_df)),
            title=f"{model_name} Topic特征重要性",
            x_label="平均绝对SHAP值",
            show_group_label=True,
        )
        _add_explanation_to_image(fig4_path, topic_explanation)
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
    explanation = """
【Topic特征说明】
───────────────────────────────────────────────

Topic（主题）特征基于LDA（Latent Dirichlet Allocation）模型对帖子内容进行主题建模。

核心特征解释：
1. topic__top_topic_idx（主导主题索引）
   - 取值范围：0 到 (n_topics-1)，如0-14
   - 含义：表示该帖子最可能属于哪个Topic
   - 注意：索引仅代表Topic编号，不具固定语义
   - 理解各Topic语义需查看其关键词

2. topic__entropy（主题分布熵）
   - 取值范围：约 0 到 log(n_topics)
   - 含义：帖子内容在各Topic上的分布均匀程度
   - 值越小（接近0）：帖子主题集中于某几个Topic
   - 值越大：帖子内容涉及多个Topic，主题分散

"""
    if topic_words:
        explanation += "各Topic关键词（用于理解Topic语义）：\n"
        for idx, words in sorted(topic_words.items()):
            explanation += f"  Topic {idx}: {', '.join(words[:5])}\n"
        explanation += "\n"

    explanation += """───────────────────────────────────────────────

如何解读Topic特征的重要性？
- SHAP值越高：该特征对模型预测影响越大
- top_topic_idx重要性高：说明该帖子属于哪个Topic对预测有重要影响
- entropy重要性高：说明帖子的主题集中/分散程度对预测有影响

建议：
- 结合Topic关键词分析哪些Topic更容易成为高热度帖子
- 关注entropy与其他特征的交互效应
"""

    return explanation


def _add_explanation_to_image(image_path: Path, explanation: str) -> None:
    """为图片添加说明文字（保存到同名.txt文件）"""
    if not image_path.exists():
        return

    txt_path = image_path.with_suffix(".txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(explanation)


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
    paths = generate_explained_feature_importance_plots(
        summary_df,
        Path(args.output),
        args.model,
        topic_words,
    )

    print("生成的图和说明：")
    for name, path in paths.items():
        if path:
            print(f"\n  {name}: {path}")
            txt_path = path.with_suffix(".txt")
            if txt_path.exists():
                print(f"    说明文件: {txt_path}")


if __name__ == "__main__":
    main()
