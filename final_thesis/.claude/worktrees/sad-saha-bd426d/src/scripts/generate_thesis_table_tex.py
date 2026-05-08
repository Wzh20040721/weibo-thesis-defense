from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _pretty_feature_name(name: str) -> str:
    mapping = {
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
    if name in mapping:
        return mapping[name]
    if name.startswith("meta__"):
        key = name.removeprefix("meta__")
        return mapping.get(key, key)
    if name.startswith("extra__"):
        key = name.removeprefix("extra__")
        return mapping.get(key, key)
    if name.startswith("tfidf__word__"):
        return f"词项：{name.removeprefix('tfidf__word__')}"
    return name


def _tex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "_": "\\_",
        "#": "\\#",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _build_tabular(columns: list[str], rows: list[list[str]], align: str) -> str:
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline"]
    lines.append(" & ".join(columns) + " \\\\")
    lines.append("\\hline")
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines)


def _wrap_table(caption_cn: str, caption_en: str, label: str, tabular: str) -> str:
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        f"{tabular}\n"
        f"\\bicaption{{{caption_cn}}}{{{caption_en}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{table}\n"
    )


def _wrap_figure(caption_cn: str, caption_en: str, label: str, image_path: str) -> str:
    return (
        "\\begin{figure}[htbp]\n"
        "\\centering\n"
        f"\\includegraphics[width=0.92\\textwidth]{{{image_path}}}\n"
        f"\\bicaption{{{caption_cn}}}{{{caption_en}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{figure}\n"
    )


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    tables_dir = root / "output" / "analysis" / "tables"
    thesis_tables_dir = root / "论文" / "tables"
    thesis_figure_tex_dir = root / "论文" / "figure_tex"
    thesis_tables_dir.mkdir(parents=True, exist_ok=True)
    thesis_figure_tex_dir.mkdir(parents=True, exist_ok=True)

    label_summary = pd.read_csv(tables_dir / "label_summary.csv")
    label_map = dict(zip(label_summary["item"], label_summary["value"]))
    sample_rows = [
        ["总样本数", f"{int(label_map['rows_total'])}"],
        ["训练集样本数", f"{int(label_map['rows_train'])}"],
        ["测试集样本数", f"{int(label_map['rows_test'])}"],
        ["总体高热度占比", f"{float(label_map['hot_rate_total']):.4f}"],
        ["互动筛选阈值", f"{float(label_map['interaction_selection_threshold']):.4f}"],
        ["高热度阈值", f"{float(label_map['heat_label_threshold']):.6f}"],
        ["评论权重", f"{float(label_map['entropy_weight_comment_num']):.4f}"],
        ["点赞权重", f"{float(label_map['entropy_weight_star_num']):.4f}"],
        ["转发权重", f"{float(label_map['entropy_weight_retweet_num']):.4f}"],
    ]
    sample_tabular = _build_tabular(
        columns=["指标", "数值"],
        rows=[[ _tex_escape(a), _tex_escape(b)] for a, b in sample_rows],
        align="ll",
    )
    _write_text(
        thesis_tables_dir / "sample_summary.tex",
        _wrap_table("样本规模与标签构造摘要", "Sample summary and label construction", "tab:sample-summary", sample_tabular),
    )

    main_metrics = pd.read_csv(tables_dir / "main_metrics.csv")
    main_metrics = main_metrics[main_metrics["model_id"].isin(["A", "B", "C"])].copy()
    main_metrics["模型"] = main_metrics["model_id"]
    main_metrics["特征集"] = main_metrics["feature_set"]
    for column in ["test_precision", "test_recall", "test_f1", "test_roc_auc"]:
        main_metrics[column] = main_metrics[column].map(lambda value: f"{float(value):.4f}")
    model_rows = main_metrics[
        ["模型", "特征集", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    ].values.tolist()
    model_tabular = _build_tabular(
        columns=["模型", "特征集", "Precision", "Recall", "F1", "ROC-AUC"],
        rows=[[ _tex_escape(item) for item in row] for row in model_rows],
        align="llcccc",
    )
    _write_text(
        thesis_tables_dir / "model_comparison.tex",
        _wrap_table("主模型测试集比较结果", "Comparison of main models on the test set", "tab:model-comparison", model_tabular),
    )

    extra_metrics_path = tables_dir / "extra_models_metrics.csv"
    if extra_metrics_path.exists():
        extra_metrics = pd.read_csv(extra_metrics_path)
        extra_metrics = extra_metrics[extra_metrics["model_id"].isin(["D", "E", "F", "G", "H"])].copy()
        extra_metrics["æ¨¡åž‹"] = extra_metrics["model_id"]
        extra_metrics["ç‰¹å¾é›†"] = extra_metrics["feature_set"]
        for column in [
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
            "test_precision_at_top5pct",
            "test_precision_at_top10pct",
        ]:
            if column in extra_metrics.columns:
                extra_metrics[column] = extra_metrics[column].map(lambda value: f"{float(value):.4f}")
        extra_rows = extra_metrics[
            [
                "æ¨¡åž‹",
                "ç‰¹å¾é›†",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_roc_auc",
                "test_pr_auc",
                "test_precision_at_top5pct",
                "test_precision_at_top10pct",
            ]
        ].values.tolist()
        extra_tabular = _build_tabular(
            columns=["æ¨¡åž‹", "ç‰¹å¾é›†", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "P@Top5%", "P@Top10%"],
            rows=[[_tex_escape(item) for item in row] for row in extra_rows],
            align="llccccccc",
        )
        _write_text(
            thesis_tables_dir / "model_extra_comparison.tex",
            _wrap_table(
                "æ¨¡åž‹ D/E/F/G/H æµ‹è¯•é›†å¯¹æ¯”ç»“æžœ",
                "Comparison of Models D/E/F/G/H on the test set",
                "tab:model-extra-comparison",
                extra_tabular,
            ),
        )

    stability_summary_path = tables_dir / "stability_multi_split_summary.csv"
    if stability_summary_path.exists():
        stability_summary = pd.read_csv(stability_summary_path)
        stability_rows = []
        for _, row in stability_summary.iterrows():
            stability_rows.append(
                [
                    _tex_escape(str(row["model_id"])),
                    _tex_escape(str(row["feature_set"])),
                    _tex_escape(f"{float(row['test_precision_mean']):.4f}±{float(row['test_precision_std']):.4f}"),
                    _tex_escape(f"{float(row['test_recall_mean']):.4f}±{float(row['test_recall_std']):.4f}"),
                    _tex_escape(f"{float(row['test_f1_mean']):.4f}±{float(row['test_f1_std']):.4f}"),
                    _tex_escape(f"{float(row['test_roc_auc_mean']):.4f}±{float(row['test_roc_auc_std']):.4f}"),
                ]
            )
        stability_tabular = _build_tabular(
            columns=["模型", "特征集", "Precision", "Recall", "F1", "ROC-AUC"],
            rows=stability_rows,
            align="llcccc",
        )
        _write_text(
            thesis_tables_dir / "stability_multi_split_summary.tex",
            _wrap_table(
                "5 次随机划分下模型稳定性比较",
                "Stability comparison across five random splits",
                "tab:stability-multi-split",
                stability_tabular,
            ),
        )
        _write_text(
            thesis_figure_tex_dir / "stability_multi_split_summary.tex",
            _wrap_figure(
                "模型 A、B、C 在 5 次随机划分下的 F1 与 ROC-AUC 均值误差线图",
                "Mean error-bar comparison of F1 and ROC-AUC across five random splits",
                "fig:stability-multi-split",
                "figures/stability_multi_split_summary.png",
            ),
        )

    optimization = json.loads((tables_dir / "model_c_optimization_report.json").read_text(encoding="utf-8-sig"))
    final_result = optimization["best_candidate"]["test_result"]
    threshold_rows = [
        ["0.47（论文采用阈值）", f"{final_result['test_metrics']['precision']:.4f}", f"{final_result['test_metrics']['recall']:.4f}", f"{final_result['test_metrics']['f1']:.4f}", f"{final_result['test_metrics']['roc_auc']:.4f}"],
        ["0.50（默认阈值）", f"{final_result['test_default_metrics']['precision']:.4f}", f"{final_result['test_default_metrics']['recall']:.4f}", f"{final_result['test_default_metrics']['f1']:.4f}", f"{final_result['test_default_metrics']['roc_auc']:.4f}"],
    ]
    threshold_tabular = _build_tabular(
        columns=["阈值方案", "Precision", "Recall", "F1", "ROC-AUC"],
        rows=[[ _tex_escape(item) for item in row] for row in threshold_rows],
        align="lcccc",
    )
    _write_text(
        thesis_tables_dir / "threshold_comparison.tex",
        _wrap_table("模型 C 不同阈值下的测试集结果", "Test results of Model C under different thresholds", "tab:threshold-comparison", threshold_tabular),
    )

    shap_top = pd.read_csv(tables_dir / "model_c_shap_top_features.csv").head(10).copy()
    shap_rows = [
        [
            _pretty_feature_name(row["feature"]),
            f"{float(row['mean_abs_shap']):.4f}",
            f"{float(row['mean_probability_delta_hot']):.4f}",
            f"{float(row['mean_probability_delta_cold']):.4f}",
        ]
        for _, row in shap_top.iterrows()
    ]
    shap_tabular = _build_tabular(
        columns=["特征", "平均绝对SHAP", "高热度样本概率贡献", "非高热度样本概率贡献"],
        rows=[[ _tex_escape(item) for item in row] for row in shap_rows],
        align="lccc",
    )
    _write_text(
        thesis_tables_dir / "shap_top_features.tex",
        _wrap_table("模型 C 全训练集 SHAP 前10特征", "Top 10 full-training SHAP features of Model C", "tab:shap-top-features", shap_tabular),
    )

    feature_definition_rows = [
        ["content_all", "原始字段", "微博全文文本，是 TF-IDF 与统计特征计算的基础输入"],
        ["publish_time", "原始字段", "微博发布时间，用于派生日历类时间元特征"],
        ["comment_num / star_num / retweet_num", "原始字段", "评论、点赞与转发次数，用于综合热度得分构造"],
        ["词级 TF-IDF", "文本表示", "1000 维 1-gram + 2-gram 稀疏词项表示"],
        ["text_length", "统计特征", "文本字符长度"],
        ["type_token_ratio", "统计特征", "不同词数与总词数之比，用于衡量词汇丰富度"],
        ["sentence_count", "统计特征", "按句末标点切分得到的句子数量"],
        ["has_link", "结构特征", "帖子是否包含网页或外链信息"],
        ["topic_count", "结构特征", "帖子中话题标签的数量"],
        ["ai_term_count", "语义词表特征", "AI 相关术语出现次数"],
        ["is_am / is_weekend / is_holiday", "时间元特征", "分别表示上午、周末与节假日发布"],
    ]
    feature_definition_tabular = _build_tabular(
        columns=["变量或特征", "类别", "说明"],
        rows=[[_tex_escape(item) for item in row] for row in feature_definition_rows],
        align="lll",
    )
    _write_text(
        thesis_tables_dir / "appendix_feature_definitions.tex",
        _wrap_table("主要变量与核心特征定义", "Definitions of main variables and core features", "tab:appendix-feature-definitions", feature_definition_tabular),
    )

    hyperparam_rows = [
        ["模型 A", "Logistic Regression", "max_iter=1000, solver=liblinear, class_weight=balanced"],
        ["模型 B", "XGBoost", "n_estimators=60, max_depth=4, learning_rate=0.10, subsample=0.9, colsample_bytree=0.9"],
        ["模型 C", "XGBoost", "n_estimators=300, max_depth=4, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, min_child_weight=1, reg_lambda=1.0, threshold=0.47"],
        ["æ¨¡åž‹ D", "XGBoost", "Feature Set D (A+B + sentiment + interactions + SVD20), early stopping"],
        ["æ¨¡åž‹ E", "XGBoost", "Hard negative mining (y=0 & p>0.6, weight=1.8), early stopping"],
        ["æ¨¡åž‹ F", "CatBoost", "SVD20 + categorical dayofweek/is_am/is_holiday, auto_class_weights=Balanced"],
        ["æ¨¡åž‹ H", "Two-stage XGBoost", "Stage1 high recall (>=0.98), Stage2 on feature set D, Final=P1*P2"],
        ["æ¨¡åž‹ G", "Stacking", "Meta logistic regression over probability outputs of C/F/H"],
        ["LightGBM", "LightGBM", "n_estimators=100, learning_rate=0.05, class_weight=balanced"],
        ["Random Forest", "Random Forest", "n_estimators=100, class_weight=balanced_subsample"],
    ]
    hyperparam_tabular = _build_tabular(
        columns=["模型", "算法", "关键参数"],
        rows=[[_tex_escape(item) for item in row] for row in hyperparam_rows],
        align="lll",
    )
    _write_text(
        thesis_tables_dir / "appendix_model_hyperparams.tex",
        _wrap_table("模型关键超参数设置", "Key hyperparameter settings", "tab:appendix-model-hyperparams", hyperparam_tabular),
    )

    descriptive_gap = pd.read_csv(tables_dir / "descriptive_feature_gap.csv").copy()
    descriptive_gap = descriptive_gap.reindex(
        descriptive_gap["standardized_gap"].abs().sort_values(ascending=False).index
    ).head(8)
    descriptive_gap_rows = [
        [
            _pretty_feature_name(str(row["feature"])),
            f"{float(row['hot_mean']):.4f}",
            f"{float(row['cold_mean']):.4f}",
            f"{float(row['standardized_gap']):.4f}",
        ]
        for _, row in descriptive_gap.iterrows()
    ]
    descriptive_gap_tabular = _build_tabular(
        columns=["特征", "高热度均值", "非高热度均值", "标准化差异"],
        rows=[[_tex_escape(item) for item in row] for row in descriptive_gap_rows],
        align="lccc",
    )
    _write_text(
        thesis_tables_dir / "appendix_descriptive_gap.tex",
        _wrap_table("高热度与非高热度组关键特征差异", "Key feature gaps between hot and non-hot groups", "tab:appendix-descriptive-gap", descriptive_gap_tabular),
    )

    time_summary = pd.read_csv(tables_dir / "time_feature_summary.csv").copy()
    time_summary_rows = [
        [
            _pretty_feature_name(str(row["feature"])),
            f"{float(row['hot_rate_with_feature']):.4f}",
            f"{float(row['hot_rate_without_feature']):.4f}",
            f"{float(row['difference']):.4f}",
        ]
        for _, row in time_summary.iterrows()
    ]
    time_summary_tabular = _build_tabular(
        columns=["特征", "特征取值为1时热帖率", "特征取值为0时热帖率", "差值"],
        rows=[[_tex_escape(item) for item in row] for row in time_summary_rows],
        align="lccc",
    )
    _write_text(
        thesis_tables_dir / "appendix_time_summary.tex",
        _wrap_table("时间与结构二值特征的热帖率差异", "Differences in hot-post rate for binary time and structure features", "tab:appendix-time-summary", time_summary_tabular),
    )


    # ---------------------------------------------------------------------
    # Fix-ups: overwrite a few outputs with unicode-escape literals to avoid
    # mojibake introduced by earlier console/editor encodings.
    # ---------------------------------------------------------------------

    def _fmt_float(value: object) -> str:
        try:
            return f"{float(value):.4f}"
        except Exception:
            return "nan"

    # Re-generate Model D/E/F/G/H comparison table (overwrites if generated earlier).
    extra_metrics_path = tables_dir / "extra_models_metrics.csv"
    if extra_metrics_path.exists():
        extra_metrics = pd.read_csv(extra_metrics_path, encoding="utf-8-sig")
        extra_metrics = extra_metrics[extra_metrics["model_id"].isin(["D", "E", "F", "G", "H"])].copy()
        for column in (
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
            "test_precision_at_top5pct",
            "test_precision_at_top10pct",
        ):
            if column in extra_metrics.columns:
                extra_metrics[column] = extra_metrics[column].map(_fmt_float)

        rows = extra_metrics[
            [
                "model_id",
                "feature_set",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_roc_auc",
                "test_pr_auc",
                "test_precision_at_top5pct",
                "test_precision_at_top10pct",
            ]
        ].values.tolist()
        tabular = _build_tabular(
            columns=[
                "\u6a21\u578b",
                "\u7279\u5f81\u96c6",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
                "PR-AUC",
                "P@Top5%",
                "P@Top10%",
            ],
            rows=[[_tex_escape(item) for item in row] for row in rows],
            align="llccccccc",
        )
        _write_text(
            thesis_tables_dir / "model_extra_comparison.tex",
            _wrap_table(
                "\u6a21\u578b D/E/F/G/H \u6d4b\u8bd5\u96c6\u5bf9\u6bd4\u7ed3\u679c",
                "Comparison of Models D/E/F/G/H on the test set",
                "tab:model-extra-comparison",
                tabular,
            ),
        )

    # Re-generate the appendix hyperparameter table with stable Chinese strings.
    hyperparam_rows_fixed = [
        ["\u6a21\u578b A", "Logistic Regression", "max_iter=1000, solver=liblinear, class_weight=balanced"],
        ["\u6a21\u578b B", "XGBoost", "n_estimators=60, max_depth=4, learning_rate=0.10, subsample=0.9, colsample_bytree=0.9"],
        ["\u6a21\u578b C", "XGBoost", "n_estimators=300, max_depth=4, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, min_child_weight=1, reg_lambda=1.0, threshold=0.47"],
        ["\u6a21\u578b D", "XGBoost", "Feature Set D (A+B + sentiment + interactions + SVD20), early stopping"],
        ["\u6a21\u578b E", "XGBoost", "Hard negative mining (y=0 & p>0.6, weight=1.8), early stopping"],
        ["\u6a21\u578b F", "CatBoost", "SVD20 + categorical dayofweek/is_am/is_holiday, auto_class_weights=Balanced"],
        ["\u6a21\u578b H", "Two-stage XGBoost", "Stage1 high recall (>=0.98), Stage2 on feature set D, Final=P1*P2"],
        ["\u6a21\u578b G", "Stacking", "Meta logistic regression over probability outputs of C/F/H"],
        ["LightGBM", "LightGBM", "n_estimators=100, learning_rate=0.05, class_weight=balanced"],
        ["Random Forest", "Random Forest", "n_estimators=100, class_weight=balanced_subsample"],
    ]
    hyperparam_tabular_fixed = _build_tabular(
        columns=["\u6a21\u578b", "\u7b97\u6cd5", "\u5173\u952e\u53c2\u6570"],
        rows=[[_tex_escape(item) for item in row] for row in hyperparam_rows_fixed],
        align="lll",
    )
    _write_text(
        thesis_tables_dir / "appendix_model_hyperparams.tex",
        _wrap_table(
            "\u6a21\u578b\u5173\u952e\u8d85\u53c2\u6570\u8bbe\u7f6e",
            "Key hyperparameter settings",
            "tab:appendix-model-hyperparams",
            hyperparam_tabular_fixed,
        ),
    )

    # Figure wrappers for extra model comparisons (writes only if figures exist).
    figures_dir = root / "output" / "analysis" / "figures"
    figure_specs = [
        (
            "extra_models_f1.tex",
            "\u6a21\u578b D/E/F/G/H \u6d4b\u8bd5\u96c6 F1 \u5bf9\u6bd4",
            "Test-set F1 comparison for Models D/E/F/G/H",
            "fig:extra-models-f1",
            "test_f1_scores_extra_models.png",
        ),
        (
            "extra_models_roc_auc.tex",
            "\u6a21\u578b D/E/F/G/H \u6d4b\u8bd5\u96c6 ROC-AUC \u5bf9\u6bd4",
            "Test-set ROC-AUC comparison for Models D/E/F/G/H",
            "fig:extra-models-roc-auc",
            "test_roc_auc_scores_extra_models.png",
        ),
        (
            "extra_models_pr_auc.tex",
            "\u6a21\u578b D/E/F/G/H \u6d4b\u8bd5\u96c6 PR-AUC \u5bf9\u6bd4",
            "Test-set PR-AUC comparison for Models D/E/F/G/H",
            "fig:extra-models-pr-auc",
            "test_pr_auc_scores_extra_models.png",
        ),
        (
            "pr_curve_comparison.tex",
            "\u4e0d\u540c\u6a21\u578b\u7684 PR \u66f2\u7ebf\u5bf9\u6bd4",
            "PR curve comparison across models",
            "fig:pr-curve-comparison",
            "pr_curve_comparison.png",
        ),
    ]
    for tex_name, caption_cn, caption_en, label, png_name in figure_specs:
        source_png = figures_dir / png_name
        if source_png.exists():
            _write_text(
                thesis_figure_tex_dir / tex_name,
                _wrap_figure(caption_cn, caption_en, label, f"figures/{png_name}"),
            )

if __name__ == "__main__":
    main()
