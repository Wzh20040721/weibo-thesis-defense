from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
OUT_PROCESS = ROOT / "final_thesis" / "process"
OUT_FIG = ROOT / "final_thesis" / "figures"

BASELINE_RUN = RESULTS / "final_model_C"
ABLATION_RUNS = {
    "移除 TF-IDF": RESULTS / "model_C_ablation_no_tfidf",
    "移除 LDA-Topic": RESULTS / "model_C_ablation_no_lda",
    "移除 Stat": RESULTS / "model_C_ablation_no_stat",
    "移除 Time": RESULTS / "model_C_ablation_no_time",
}

METRIC_COLUMNS = {
    "test_precision": "Precision",
    "test_recall": "Recall",
    "test_f1": "F1",
    "test_roc_auc": "ROC-AUC",
    "test_pr_auc": "PR-AUC",
    "test_precision_at_top5pct": "Top5% P",
    "test_precision_at_top10pct": "Top10% P",
}


def latest_run(run_root: Path) -> Path:
    if (run_root / "metrics" / "evaluation_metrics.csv").exists():
        return run_root
    runs = [p for p in run_root.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No runs found under {run_root}")
    return sorted(runs, key=lambda p: p.name)[-1]


def read_metrics(label: str, run_path: Path, removed_group: str) -> dict[str, object]:
    run_dir = latest_run(run_path)
    metrics = pd.read_csv(run_dir / "metrics" / "evaluation_metrics.csv").iloc[0].to_dict()
    row = {
        "实验": label,
        "移除特征组": removed_group,
        "结果目录": str(run_dir.relative_to(ROOT)),
    }
    for src, dst in METRIC_COLUMNS.items():
        row[dst] = float(metrics[src])
    return row


def configure_plot() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def plot_metric(df: pd.DataFrame, metric: str, out_name: str) -> None:
    chart = df.copy()
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    colors = ["#3D6F9F" if x == "完整模型 C" else "#8AA9C5" for x in chart["实验"]]
    bars = ax.bar(chart["实验"], chart[metric], color=colors)
    base_value = float(chart.loc[chart["实验"] == "完整模型 C", metric].iloc[0])
    ax.axhline(base_value, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.001,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title(f"模型 C 真实消融实验：{metric} 对比", fontsize=13)
    ax.set_ylabel(metric)
    ax.set_ylim(max(0, chart[metric].min() - 0.025), min(1.0, chart[metric].max() + 0.035))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    plt.xticks(rotation=18, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / out_name, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_PROCESS.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    configure_plot()

    rows = [read_metrics("完整模型 C", BASELINE_RUN, "完整保留")]
    rows.extend(read_metrics(label, path, label.replace("移除 ", "")) for label, path in ABLATION_RUNS.items())
    df = pd.DataFrame(rows)

    baseline = df.loc[df["实验"] == "完整模型 C"].iloc[0]
    delta_rows = []
    for _, row in df.iterrows():
        delta = row.to_dict()
        if row["实验"] == "完整模型 C":
            for col in METRIC_COLUMNS.values():
                delta[f"{col} 差值"] = 0.0
        else:
            for col in METRIC_COLUMNS.values():
                delta[f"{col} 差值"] = float(baseline[col]) - float(row[col])
        delta_rows.append(delta)
    delta_df = pd.DataFrame(delta_rows)

    df.to_csv(OUT_PROCESS / "ch5_true_ablation_results.csv", index=False, encoding="utf-8-sig")
    delta_df.to_csv(OUT_PROCESS / "ch5_true_ablation_delta.csv", index=False, encoding="utf-8-sig")

    plot_metric(df, "F1", "ch5_ablation_f1.png")
    plot_metric(df, "ROC-AUC", "ch5_ablation_roc_auc.png")
    plot_metric(df, "PR-AUC", "ch5_ablation_pr_auc.png")

    table_cols = ["实验", "移除特征组", *METRIC_COLUMNS.values()]
    md = df[table_cols].copy()
    for col in METRIC_COLUMNS.values():
        md[col] = md[col].map(lambda x: f"{x:.4f}")
    (OUT_PROCESS / "ch5_true_ablation_results_table.md").write_text(
        md.to_markdown(index=False),
        encoding="utf-8",
    )

    delta_md = delta_df[["实验", "移除特征组", "F1 差值", "ROC-AUC 差值", "PR-AUC 差值"]].copy()
    for col in ["F1 差值", "ROC-AUC 差值", "PR-AUC 差值"]:
        delta_md[col] = delta_md[col].map(lambda x: f"{x:+.4f}")
    (OUT_PROCESS / "ch5_true_ablation_delta_table.md").write_text(
        delta_md.to_markdown(index=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
