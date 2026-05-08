from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path.cwd()
FINAL = ROOT / "final_thesis"
PROC = FINAL / "process"
FIG = FINAL / "figures"
DRAFTS = FINAL / "drafts"


def ensure_dirs():
    for path in [FINAL, PROC, FIG, DRAFTS]:
        path.mkdir(parents=True, exist_ok=True)


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main():
    ensure_dirs()

    for src in [
        ROOT / "thesis" / "原始论文改动位置判断.md",
        ROOT / "experiments" / "results" / "final_models_results_summary.md",
    ]:
        copy_if_exists(src, PROC / src.name)

    runs = {
        "A": ROOT / "experiments/results/final_model_A/20260427_141444",
        "B": ROOT / "experiments/results/final_model_B/20260427_141507",
        "C": ROOT / "experiments/results/final_model_C/20260427_141715",
        "D": ROOT / "experiments/results/final_model_D/20260427_141949",
        "E": ROOT / "experiments/results/final_model_E/20260427_142221",
        "F": ROOT / "experiments/results/final_model_F/20260427_142511",
    }
    strategies = {
        "A": "Text-TFIDF + Time",
        "B": "Text-TFIDF + Time + LDA-Topic",
        "C": "Text-TFIDF + Time + LDA-Topic + Stat",
        "D": "C + Sentiment",
        "E": "C + Hard Negative Mining",
        "F": "C + Two-Stage XGBoost",
    }

    rows = []
    for model_id, run_dir in runs.items():
        metrics = pd.read_csv(run_dir / "metrics/evaluation_metrics.csv").iloc[0].to_dict()
        rows.append(
            {
                "model": model_id,
                "feature_strategy": strategies[model_id],
                "precision": metrics["test_precision"],
                "recall": metrics["test_recall"],
                "f1": metrics["test_f1"],
                "roc_auc": metrics["test_roc_auc"],
                "pr_auc": metrics["test_pr_auc"],
                "top5_precision": metrics["test_precision_at_top5pct"],
                "top10_precision": metrics["test_precision_at_top10pct"],
                "run_dir": str(run_dir.relative_to(ROOT)),
            }
        )
    perf = pd.DataFrame(rows)
    perf.to_csv(PROC / "模型结果汇总表.csv", index=False, encoding="utf-8-sig")

    for model_id, run_dir in runs.items():
        out_dir = PROC / f"final_model_{model_id}"
        out_dir.mkdir(exist_ok=True)
        for rel in [
            "metrics/evaluation_metrics.csv",
            "configs/experiment_config.yaml",
            "configs/label_info.yaml",
            "data/shap_summary.csv",
        ]:
            src = run_dir / rel
            if src.exists():
                copy_if_exists(src, out_dir / Path(rel).name)

    figure_sources = {
        "ln_dist_by_verified_type.png": ROOT / "data/ln_dist_by_verified_type.png",
        "ln_dist_by_follower_tier.png": ROOT / "data/ln_dist_by_follower_tier.png",
        "ln_dist_boxplot_comparison.png": ROOT / "data/ln_dist_boxplot_comparison.png",
        "yellow_v_ln_distribution.png": ROOT / "data/yellow_v_ln_distribution.png",
        "model_C_feature_importance.png": runs["C"] / "plots/feature_importance.png",
        "model_C_feature_importance_without_text.png": runs["C"]
        / "plots/feature_importance_without_text.png",
        "model_C_feature_importance_only_topic.png": runs["C"]
        / "plots/feature_importance_only_topic.png",
        "model_C_feature_importance_only_tfidf.png": runs["C"]
        / "plots/feature_importance_only_tfidf.png",
        "model_C_feature_importance_with_tfidf_and_topic.png": runs["C"]
        / "plots/feature_importance_with_tfidf_and_topic.png",
        "model_C_roc_curve.png": runs["C"] / "plots/roc_curve.png",
        "model_C_pr_curve.png": runs["C"] / "plots/pr_curve.png",
        "model_C_confusion_matrix.png": runs["C"] / "plots/confusion_matrix.png",
        "model_D_roc_curve.png": runs["D"] / "plots/roc_curve.png",
        "model_F_pr_curve.png": runs["F"] / "plots/pr_curve.png",
        "model_F_confusion_matrix.png": runs["F"] / "plots/confusion_matrix.png",
    }
    manifest = []
    for dst_name, src in figure_sources.items():
        if src.exists():
            copy_if_exists(src, FIG / dst_name)
            manifest.append({"file": dst_name, "source": str(src.relative_to(ROOT))})
    pd.DataFrame(manifest).to_csv(PROC / "图表来源清单.csv", index=False, encoding="utf-8-sig")

    yellow_v = pd.read_csv(ROOT / "data/clean/yellow_v_posts.csv")
    for col in ["comment_num", "star_num", "retweet_num"]:
        yellow_v[col] = pd.to_numeric(yellow_v[col], errors="coerce").fillna(0)
    yellow_v["total_engagement"] = yellow_v[["comment_num", "star_num", "retweet_num"]].sum(axis=1)
    yellow_v["ln_total_engagement_plus1"] = np.log1p(yellow_v["total_engagement"])
    weights = {
        "comment_num": 0.33764626798132447,
        "star_num": 0.2371487061041565,
        "retweet_num": 0.425205025914519,
    }
    for col in weights:
        min_value = yellow_v[col].min()
        max_value = yellow_v[col].max()
        yellow_v[col + "_norm"] = 0 if max_value == min_value else (yellow_v[col] - min_value) / (
            max_value - min_value
        )
    yellow_v["heat_score"] = sum(weights[col] * yellow_v[col + "_norm"] for col in weights)
    q_threshold = yellow_v["heat_score"].quantile(0.5)
    yellow_v["is_high_attention"] = (yellow_v["heat_score"] >= q_threshold).astype(int)

    sample_stats = pd.DataFrame(
        [
            {"item": "最终黄V帖子数", "value": len(yellow_v)},
            {"item": "最终黄V用户数", "value": yellow_v["uid"].nunique()},
            {"item": "年份范围", "value": f"{int(yellow_v['year'].min())}--{int(yellow_v['year'].max())}"},
            {"item": "样本中位数阈值", "value": q_threshold},
            {"item": "高关注帖子数", "value": int(yellow_v["is_high_attention"].sum())},
            {"item": "高关注比例", "value": float(yellow_v["is_high_attention"].mean())},
            {"item": "ln(总互动量+1)均值", "value": float(yellow_v["ln_total_engagement_plus1"].mean())},
            {"item": "ln(总互动量+1)标准差", "value": float(yellow_v["ln_total_engagement_plus1"].std())},
            {"item": "ln(总互动量+1)中位数", "value": float(yellow_v["ln_total_engagement_plus1"].median())},
        ]
    )
    sample_stats.to_csv(PROC / "样本与标签概况.csv", index=False, encoding="utf-8-sig")

    desc_cols = [
        "comment_num",
        "star_num",
        "retweet_num",
        "total_engagement",
        "ln_total_engagement_plus1",
    ]
    desc = yellow_v[desc_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    desc["skew"] = yellow_v[desc_cols].skew()
    desc["kurtosis"] = yellow_v[desc_cols].kurtosis()
    desc.to_csv(PROC / "互动分布描述统计.csv", encoding="utf-8-sig")

    shap_summary = pd.read_csv(runs["C"] / "data/shap_summary.csv")

    def group_of(feature: str) -> str:
        if feature.startswith("tfidf__"):
            return "Text-TFIDF"
        if feature.startswith("topic__"):
            return "LDA-Topic"
        if feature.startswith("text__"):
            return "Stat"
        if feature.startswith("time__"):
            return "Time"
        if feature.startswith("sentiment__"):
            return "Sentiment"
        return "Other"

    shap_summary["feature_group"] = shap_summary["feature"].map(group_of)
    group = (
        shap_summary.groupby("feature_group", as_index=False)
        .agg(
            total_mean_abs_shap=("mean_abs_shap", "sum"),
            mean_abs_shap=("mean_abs_shap", "mean"),
            feature_count=("feature", "count"),
            mean_direction=("mean_shap", "mean"),
        )
        .sort_values("total_mean_abs_shap", ascending=False)
    )
    group["share"] = group["total_mean_abs_shap"] / group["total_mean_abs_shap"].sum()
    group.to_csv(PROC / "feature_group_importance_model_C.csv", index=False, encoding="utf-8-sig")
    shap_summary.sort_values("mean_abs_shap", ascending=False).head(30).to_csv(
        PROC / "model_C_top30_shap_features.csv", index=False, encoding="utf-8-sig"
    )
    shap_summary[shap_summary["feature"].str.startswith("topic__")].sort_values(
        "mean_abs_shap", ascending=False
    ).to_csv(PROC / "model_C_topic_shap_features.csv", index=False, encoding="utf-8-sig")
    shap_summary[shap_summary["feature"].str.startswith("tfidf__")].sort_values(
        "mean_abs_shap", ascending=False
    ).head(50).to_csv(PROC / "model_C_tfidf_top50_features.csv", index=False, encoding="utf-8-sig")
    shap_summary[
        shap_summary["feature"].str.startswith("text__") | shap_summary["feature"].str.startswith("time__")
    ].sort_values("mean_abs_shap", ascending=False).to_csv(
        PROC / "model_C_interpretable_features.csv", index=False, encoding="utf-8-sig"
    )

    y_score = np.load(runs["C"] / "data/y_score.npy")
    y_test = np.load(runs["C"] / "data/y_test.npy")
    y_pred = (y_score >= 0.47).astype(int)
    confusion = pd.DataFrame(
        [
            {"type": "TP 高关注预测正确", "count": int(((y_pred == 1) & (y_test == 1)).sum())},
            {"type": "FP 低关注误判为高关注", "count": int(((y_pred == 1) & (y_test == 0)).sum())},
            {"type": "TN 低关注预测正确", "count": int(((y_pred == 0) & (y_test == 0)).sum())},
            {"type": "FN 高关注误判为低关注", "count": int(((y_pred == 0) & (y_test == 1)).sum())},
        ]
    )
    confusion.to_csv(PROC / "model_C_confusion_counts.csv", index=False, encoding="utf-8-sig")

    (PROC / "可解释性分析材料清单.md").write_text(
        "# 可解释性分析材料清单\n\n"
        "- 模型C全局图：feature_importance*.png 已复制到 figures。\n"
        "- 特征组贡献：feature_group_importance_model_C.csv。\n"
        "- Top特征：model_C_top30_shap_features.csv。\n"
        "- Topic贡献：model_C_topic_shap_features.csv。\n"
        "- TF-IDF贡献：model_C_tfidf_top50_features.csv。\n"
        "- 可解释低维特征：model_C_interpretable_features.csv。\n"
        "- 误判统计：model_C_confusion_counts.csv。\n",
        encoding="utf-8",
    )
    (PROC / "修改说明.md").write_text(
        "# 修改说明\n\n"
        "本轮先产出 Markdown 论文稿，后续再由 Markdown 转写为 LaTeX。正式源稿依据 "
        "thesis/毕业论文.tex，但不处理 LyX。核心口径改为黄V高活跃用户样本、熵权法前50%高关注标签、"
        "A--F模型体系，并删除旧 CatBoost/Stacking/G/H/SVD/时间交互主线。\n",
        encoding="utf-8",
    )

    print("Generated final_thesis assets")
    print(sample_stats.to_string(index=False))
    print(group.to_string(index=False))
    print(confusion.to_string(index=False))


if __name__ == "__main__":
    main()
