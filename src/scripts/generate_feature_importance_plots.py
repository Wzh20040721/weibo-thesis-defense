"""生成4张特征重要性图的脚本

图1: 有TF-IDF（作为一组）+ 有Topic（作为一组）
图2: 没有TF-IDF和Topic
图3: 只有TF-IDF
图4: 只有Topic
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
            return "主题熵"
        if "top_topic_idx" in name:
            return "主导主题"
        return name.replace("topic__", "主题:")
    return name


def generate_4_feature_importance_plots(
    summary_df: pd.DataFrame,
    output_dir: Path,
    model_name: str = "Model C",
) -> dict[str, Path]:
    """生成4张特征重要性图

    Args:
        summary_df: SHAP summary DataFrame
        output_dir: 输出目录
        model_name: 模型名称

    Returns:
        dict: 各图的保存路径
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建特征组汇总
    feature_group_df = summarize_shap_feature_groups(summary_df, tfidf_aggregate=True)

    # 图1: 有TF-IDF（作为一组）+ 有Topic（作为一组）
    fig1_path = output_dir / "feature_importance_with_tfidf_and_topic.png"
    plot_feature_group_comparison(
        feature_group_df,
        fig1_path,
        title=f"{model_name} 特征组贡献（TF-IDF+Topic聚合）",
        x_label="SHAP值总和",
    )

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
    else:
        fig3_path = None

    # 图4: 只有Topic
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
    else:
        fig4_path = None

    return {
        "fig1_with_tfidf_and_topic": fig1_path,
        "fig2_without_text": fig2_path,
        "fig3_only_tfidf": fig3_path,
        "fig4_only_topic": fig4_path,
    }


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="生成4张特征重要性图")
    parser.add_argument("--input", required=True, help="SHAP summary CSV文件路径")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--model", default="Model C", help="模型名称")

    args = parser.parse_args()

    # 读取SHAP summary
    summary_df = pd.read_csv(args.input)

    # 生成4张图
    paths = generate_4_feature_importance_plots(
        summary_df,
        Path(args.output),
        args.model,
    )

    print("生成的图：")
    for name, path in paths.items():
        if path:
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
