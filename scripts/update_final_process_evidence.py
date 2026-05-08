from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "final_thesis" / "process"
FIG = ROOT / "final_thesis" / "figures"

RUNS = {
    "A": ROOT / "experiments/results/final_model_A/20260428_195128",
    "B": ROOT / "experiments/results/final_model_B/20260428_195220",
    "C": ROOT / "experiments/results/final_model_C/20260428_195444",
    "D": ROOT / "experiments/results/final_model_D/20260428_195737",
    "E": ROOT / "experiments/results/final_model_E/20260428_200028",
    "F": ROOT / "experiments/results/final_model_F/20260428_200338",
}

STRATEGIES = {
    "A": "TF-IDF + Time",
    "B": "A + LDA-Topic",
    "C": "B + Stat",
    "D": "C + Sentiment",
    "E": "C + Hard Negative Mining",
    "F": "C + Two-Stage XGBoost",
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def feature_group(feature: str) -> str:
    if feature.startswith("tfidf__"):
        return "TF-IDF 词项"
    if feature.startswith("topic__"):
        return "LDA 主题"
    if feature.startswith("text__"):
        return "结构化文本"
    if feature.startswith("time__"):
        return "时间特征"
    if feature.startswith("sentiment__"):
        return "情绪特征"
    return "其他"


def sync_model_evidence() -> None:
    for model_id, run_dir in RUNS.items():
        out_dir = PROC / f"final_model_{model_id}"
        out_dir.mkdir(exist_ok=True)
        for source_rel, target_name in [
            ("metrics/evaluation_metrics.csv", "evaluation_metrics.csv"),
            ("configs/experiment_config.yaml", "experiment_config.yaml"),
            ("configs/label_info.yaml", "label_info.yaml"),
            ("data/feature_names.json", "feature_names.json"),
            ("data/shap_summary.csv", "shap_summary.csv"),
            ("predictions/predictions.csv", "predictions.csv"),
        ]:
            source = run_dir / source_rel
            if source.exists():
                shutil.copy2(source, out_dir / target_name)


def sync_model_plots() -> pd.DataFrame:
    plot_sources = {
        "model_C_confusion_matrix.png": RUNS["C"] / "plots/confusion_matrix.png",
        "model_C_feature_importance.png": RUNS["C"] / "plots/feature_importance.png",
        "model_C_feature_importance_only_tfidf.png": RUNS["C"] / "plots/feature_importance_only_tfidf.png",
        "model_C_feature_importance_only_topic.png": RUNS["C"] / "plots/feature_importance_only_topic.png",
        "model_C_feature_importance_with_tfidf_and_topic.png": RUNS["C"] / "plots/feature_importance_with_tfidf_and_topic.png",
        "model_C_roc_curve.png": RUNS["C"] / "plots/roc_curve.png",
        "model_C_pr_curve.png": RUNS["C"] / "plots/pr_curve.png",
        "model_D_roc_curve.png": RUNS["D"] / "plots/roc_curve.png",
        "model_F_confusion_matrix.png": RUNS["F"] / "plots/confusion_matrix.png",
        "model_F_pr_curve.png": RUNS["F"] / "plots/pr_curve.png",
    }
    rows = []
    for figure_name, source in plot_sources.items():
        if not source.exists():
            continue
        shutil.copy2(source, FIG / figure_name)
        rows.append(
            {
                "图表文件": f"figures/{figure_name}",
                "来源文件": rel(source),
                "来源类型": "最新 final 实验输出",
            }
        )
    return pd.DataFrame(rows)


def rebuild_model_summary() -> None:
    rows = []
    for model_id, run_dir in RUNS.items():
        metrics = pd.read_csv(run_dir / "metrics/evaluation_metrics.csv").iloc[0]
        rows.append(
            {
                "模型": model_id,
                "特征/方法": STRATEGIES[model_id],
                "结果目录": rel(run_dir),
                "Precision": float(metrics["test_precision"]),
                "Recall": float(metrics["test_recall"]),
                "F1": float(metrics["test_f1"]),
                "ROC-AUC": float(metrics["test_roc_auc"]),
                "PR-AUC": float(metrics["test_pr_auc"]),
                "Top5% Precision": float(metrics["test_precision_at_top5pct"]),
                "Top10% Precision": float(metrics["test_precision_at_top10pct"]),
            }
        )
    pd.DataFrame(rows).to_csv(PROC / "模型结果汇总表.csv", index=False, encoding="utf-8-sig")


def rebuild_model_c_shap_process() -> None:
    shap_summary = pd.read_csv(RUNS["C"] / "data/shap_summary.csv")
    shap_summary["feature_group"] = shap_summary["feature"].map(feature_group)

    group = (
        shap_summary.groupby("feature_group")
        .agg(
            feature_count=("feature", "count"),
            nonzero_feature_count=("mean_abs_shap", lambda s: int((s > 0).sum())),
            sum_mean_abs_shap=("mean_abs_shap", "sum"),
            mean_abs_shap=("mean_abs_shap", "mean"),
            mean_shap=("mean_shap", "mean"),
        )
        .reset_index()
        .sort_values("sum_mean_abs_shap", ascending=False)
    )
    group.insert(0, "source_run", rel(RUNS["C"]))
    group.to_csv(PROC / "feature_group_importance_model_C.csv", index=False, encoding="utf-8-sig")

    shap_summary.sort_values("mean_abs_shap", ascending=False).head(30).to_csv(
        PROC / "model_C_top30_shap_features.csv", index=False, encoding="utf-8-sig"
    )
    shap_summary[shap_summary["feature"].str.startswith("tfidf__")].sort_values(
        "mean_abs_shap", ascending=False
    ).head(50).to_csv(PROC / "model_C_tfidf_top50_features.csv", index=False, encoding="utf-8-sig")
    shap_summary[shap_summary["feature"].str.startswith("topic__")].sort_values(
        "mean_abs_shap", ascending=False
    ).to_csv(PROC / "model_C_topic_shap_features.csv", index=False, encoding="utf-8-sig")
    shap_summary[shap_summary["feature"].str.startswith(("text__", "time__"))].sort_values(
        "mean_abs_shap", ascending=False
    ).to_csv(PROC / "model_C_interpretable_features.csv", index=False, encoding="utf-8-sig")


def rebuild_confusion_counts() -> None:
    y_true = np.load(RUNS["C"] / "data/y_test.npy")
    y_score = np.load(RUNS["C"] / "data/y_score.npy")
    y_pred = (y_score >= 0.47).astype(int)
    rows = [
        ("TP 高关注预测正确", int(((y_pred == 1) & (y_true == 1)).sum())),
        ("FP 低关注误判为高关注", int(((y_pred == 1) & (y_true == 0)).sum())),
        ("TN 低关注预测正确", int(((y_pred == 0) & (y_true == 0)).sum())),
        ("FN 高关注误判为低关注", int(((y_pred == 0) & (y_true == 1)).sum())),
    ]
    pd.DataFrame(
        [
            {"类型": label, "数量": count, "阈值": 0.47, "来源结果目录": rel(RUNS["C"])}
            for label, count in rows
        ]
    ).to_csv(PROC / "model_C_confusion_counts.csv", index=False, encoding="utf-8-sig")


def rebuild_threshold_assets(manifest: pd.DataFrame) -> pd.DataFrame:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    frames = []
    rows = manifest.to_dict("records")
    for model_id in ["C", "D"]:
        y_true = np.load(RUNS[model_id] / "data/y_test.npy")
        y_score = np.load(RUNS[model_id] / "data/y_score.npy")
        table_rows = []
        for threshold in np.arange(0.10, 0.91, 0.02):
            y_pred = (y_score >= threshold).astype(int)
            table_rows.append(
                {
                    "model": model_id,
                    "threshold": round(float(threshold), 2),
                    "precision": precision_score(y_true, y_pred, zero_division=0),
                    "recall": recall_score(y_true, y_pred, zero_division=0),
                    "f1": f1_score(y_true, y_pred, zero_division=0),
                    "positive_pred_rate": float(y_pred.mean()),
                    "source_run": rel(RUNS[model_id]),
                }
            )
        df = pd.DataFrame(table_rows)
        df.to_csv(PROC / f"model_{model_id}_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
        frames.append(df)

        fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=220)
        ax.plot(df["threshold"], df["precision"], label="Precision", linewidth=2.2)
        ax.plot(df["threshold"], df["recall"], label="Recall", linewidth=2.2)
        ax.plot(df["threshold"], df["f1"], label="F1", linewidth=2.2)
        ax.plot(df["threshold"], df["positive_pred_rate"], label="预测为高关注比例", linewidth=1.8, linestyle="--")
        best = df.loc[df["f1"].idxmax()]
        ax.scatter([best["threshold"]], [best["f1"]], s=56, zorder=5)
        ax.annotate(
            f"F1最优阈值 {best['threshold']:.2f}",
            xy=(best["threshold"], best["f1"]),
            xytext=(best["threshold"] + 0.03, min(best["f1"] + 0.07, 0.98)),
            arrowprops={"arrowstyle": "->", "lw": 1.0},
            fontsize=10,
        )
        ax.set_title(f"模型 {model_id} 阈值敏感性分析", fontsize=14)
        ax.set_xlabel("分类阈值")
        ax.set_ylabel("指标值")
        ax.set_xlim(0.10, 0.90)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f"model_{model_id}_threshold_sensitivity.png", bbox_inches="tight")
        plt.close(fig)

        rows.append(
            {
                "图表文件": f"figures/model_{model_id}_threshold_sensitivity.png",
                "来源文件": f"final_thesis/process/model_{model_id}_threshold_sensitivity.csv",
                "来源类型": "最新 final 实验 y_test/y_score 重算",
            }
        )

    pd.concat(frames, ignore_index=True).to_csv(
        PROC / "ch5_threshold_sensitivity_C_D.csv", index=False, encoding="utf-8-sig"
    )
    return pd.DataFrame(rows)


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sync_model_evidence()
    manifest = sync_model_plots()
    rebuild_model_summary()
    rebuild_model_c_shap_process()
    rebuild_confusion_counts()
    manifest = rebuild_threshold_assets(manifest)
    manifest.to_csv(PROC / "图表来源清单.csv", index=False, encoding="utf-8-sig")
    print("Updated final thesis process evidence and latest figures.")


if __name__ == "__main__":
    main()
