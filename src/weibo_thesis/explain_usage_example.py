"""使用示例：explain模块的TF-IDF聚合和Topic展示功能

本模块提供了SHAP特征重要性分析功能，特别支持：
1. TF-IDF特征作为整体展示（而不是单独展示每个词项）
2. Topic主题信息展示
3. 特征组汇总对比
"""

from weibo_thesis.explain import (
    aggregate_xgboost_shap_summary,
    summarize_shap_feature_groups,
    export_feature_importance_bar,
    plot_feature_group_comparison,
)

# 示例1：生成SHAP特征重要性可视化（TF-IDF作为整体）
# ============================================================

def example_tfidf_aggregation():
    """示例：如何生成TF-IDF聚合的特征重要性图"""

    # 假设你有一个训练好的XGBoost模型和一个特征矩阵
    # model = your_trained_xgboost_model
    # X_test = your_test_feature_matrix
    # feature_names = your_feature_names_list  # 例如：['tfidf__word__大模型', 'tfidf__word__算力', ...]
    # labels = your_labels  # 例如：np.array([0, 1, 1, 0, ...])

    # 步骤1：计算SHAP摘要
    # summary_df = aggregate_xgboost_shap_summary(
    #     model,
    #     X_test,
    #     feature_names,
    #     labels=labels,
    # )

    # 步骤2：将TF-IDF特征聚合为特征组
    # feature_group_df = summarize_shap_feature_groups(summary_df, tfidf_aggregate=True)

    # 步骤3：生成特征组对比图
    # plot_feature_group_comparison(
    #     feature_group_df,
    #     output_path="output/shap_feature_groups.png",
    #     title="特征组重要性对比",
    #     x_label="SHAP值总和",
    # )

    print("TF-IDF聚合示例完成")
    print("功能：")
    print("  - TF-IDF词项特征 (tfidf__word__*) 被聚合为一个 'text_tfidf' 组")
    print("  - SVD特征 (tfidf__svd__*) 被聚合为一个 'text_svd' 组")
    print("  - Topic特征 (topic__*) 被聚合为一个 'topic_features' 组")
    print("  - 其他特征单独展示")


# 示例2：生成带标签的特征重要性图
# ============================================================

def example_feature_labels():
    """示例：如何生成带有清晰标签的特征重要性图"""

    # 步骤1：获取SHAP摘要
    # summary_df = aggregate_xgboost_shap_summary(...)

    # 步骤2：生成特征重要性图，自动添加标签
    # export_feature_importance_bar(
    #     summary_df,
    #     output_path="output/shap_top_features.png",
    #     metric="mean_abs_shap",
    #     top_n=15,
    #     title="Top 15 特征重要性",
    #     x_label="Mean |SHAP|",
    #     show_group_label=True,  # 自动将TF-IDF显示为"TF-IDF词项组"
    # )

    print("特征标签示例完成")
    print("自动标签转换：")
    print("  - 'tfidf__word__xxx' → 'TF-IDF词项组'")
    print("  - 'tfidf__svd__xx' → 'SVD成分 (xx)'")
    print("  - 'topic__xxx' → '主题: xxx'")
    print("  - 'meta__xxx' → '时间特征: xxx'")
    print("  - 'extra__xxx' → '文本特征: xxx'")


# 示例3：在论文中使用
# ============================================================

def example_thesis_usage():
    """示例：如何在论文实验中集成这些功能"""

    # 在run_full_experiment.py或generate_thesis_assets.py中：
    #
    # from weibo_thesis.explain import (
    #     aggregate_xgboost_shap_summary,
    #     summarize_shap_feature_groups,
    #     export_feature_importance_bar,
    #     plot_feature_group_comparison,
    # )
    #
    # # 计算SHAP摘要
    # summary_df = aggregate_xgboost_shap_summary(
    #     model_c,
    #     train_pack.X_ab,
    #     train_pack.feature_names_ab,
    #     labels=train_df["is_hot"],
    # )
    #
    # # 聚合特征组
    # feature_group_df = summarize_shap_feature_groups(summary_df)
    #
    # # 生成特征组对比图（论文中使用）
    # plot_feature_group_comparison(
    #     feature_group_df,
    #     output_path="output/chapter5/shap_feature_group_importance.png",
    #     title="模型C特征组贡献",
    # )
    #
    # # 生成Top特征图（补充材料中使用）
    # export_feature_importance_bar(
    #     summary_df,
    #     output_path="output/chapter5/shap_top_features.png",
    #     metric="mean_abs_shap",
    #     top_n=15,
    #     title="Top 15 特征SHAP重要性",
    # )

    print("论文使用示例完成")


if __name__ == "__main__":
    print("=" * 60)
    print("explain模块使用示例")
    print("=" * 60)
    example_tfidf_aggregation()
    print()
    example_feature_labels()
    print()
    example_thesis_usage()
    print()
    print("=" * 60)
    print("所有示例完成！")
    print("=" * 60)
