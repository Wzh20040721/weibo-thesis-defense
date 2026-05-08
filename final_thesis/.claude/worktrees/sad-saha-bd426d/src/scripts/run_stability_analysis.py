from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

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

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.labeling import build_labels
from weibo_thesis.paths import project_paths
from weibo_thesis.plots import ensure_artifact_layout
from weibo_thesis.stability import (
    DEFAULT_STABILITY_SEEDS,
    model_order_is_consistent,
    run_multi_split_stability_analysis,
    summarize_multi_split_metrics,
)


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _log(message: str, log_path: Path) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _save_stability_figure(summary_df: pd.DataFrame, output_png: Path) -> Path:
    summary_df = summary_df.copy()
    model_labels = summary_df["model_id"].tolist()
    x_positions = np.arange(len(model_labels))
    colors = ["#6b7280", "#2563eb", "#ea580c"]
    metrics = [
        ("test_f1_mean", "test_f1_std", "F1"),
        ("test_roc_auc_mean", "test_roc_auc_std", "ROC-AUC"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True)

    for ax, (mean_key, std_key, title) in zip(axes, metrics, strict=True):
        means = summary_df[mean_key].to_numpy(dtype=float)
        stds = summary_df[std_key].to_numpy(dtype=float)
        ax.errorbar(
            x_positions,
            means,
            yerr=stds,
            fmt="o-",
            linewidth=2.0,
            markersize=6.5,
            capsize=5,
            color="#1f2937",
            ecolor="#4b5563",
        )
        for x, mean, color in zip(x_positions, means, colors[: len(model_labels)], strict=True):
            ax.scatter([x], [mean], s=80, color=color, zorder=3)
            ax.text(x, mean + 0.005, f"{mean:.4f}", ha="center", va="bottom", fontsize=9)

        ax.set_xticks(x_positions)
        ax.set_xticklabels(model_labels)
        ax.set_title(f"{title} 均值与标准差")
        ax.set_ylabel(title)
        ax.set_ylim(max(0.0, means.min() - 0.04), min(1.0, means.max() + 0.06))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)

    fig.suptitle("模型 A、B、C 在 5 次随机划分下的稳定性比较", fontsize=13)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _copy_figure_to_thesis(source_png: Path, thesis_dir: Path) -> Path:
    thesis_figures_dir = thesis_dir / "figures"
    thesis_figures_dir.mkdir(parents=True, exist_ok=True)
    target = thesis_figures_dir / source_png.name
    shutil.copy2(source_png, target)
    return target


def main() -> dict[str, Any]:
    started = time.time()
    paths = project_paths()
    layout = ensure_artifact_layout(paths.output_dir)
    tables_dir = layout["tables_dir"]
    figures_dir = layout["figures_dir"]
    logs_dir = layout["logs_dir"]
    log_path = logs_dir / "run_stability_analysis_progress.log"
    log_path.write_text("", encoding="utf-8")

    _log(f"Loading dataset from {paths.raw_csv}", log_path)
    raw_df = load_raw_weibo_csv(paths.raw_csv)

    _log("Rebuilding entropy-weighted labels with the locked main-experiment setting", log_path)
    labeled_df, _, _ = build_labels(raw_df, selection_quantile=0.8, label_quantile=0.8)

    _log(
        "Running repeated stratified random-split analysis for seeds "
        + ", ".join(str(seed) for seed in DEFAULT_STABILITY_SEEDS),
        log_path,
    )
    metrics_df = run_multi_split_stability_analysis(
        labeled_df,
        seeds=DEFAULT_STABILITY_SEEDS,
        include=("A", "B", "C"),
        feature_cache_dir=paths.feature_cache_dir,
    )
    summary_df = summarize_multi_split_metrics(metrics_df)

    metrics_path = _write_csv(metrics_df, tables_dir / "stability_multi_split_metrics.csv")
    summary_path = _write_csv(summary_df, tables_dir / "stability_multi_split_summary.csv")
    _log(f"Wrote stability metrics: {metrics_path}", log_path)
    _log(f"Wrote stability summary: {summary_path}", log_path)

    figure_path = _save_stability_figure(summary_df, figures_dir / "stability_multi_split_summary.png")
    thesis_figure_path = _copy_figure_to_thesis(figure_path, paths.thesis_dir)
    _log(f"Wrote stability figure: {figure_path}", log_path)
    _log(f"Copied thesis figure: {thesis_figure_path}", log_path)

    consistency = {
        "f1_c_greater_b_greater_a": model_order_is_consistent(
            summary_df,
            metric="test_f1_mean",
            expected_order=("C", "B", "A"),
        ),
        "roc_auc_c_greater_b_greater_a": model_order_is_consistent(
            summary_df,
            metric="test_roc_auc_mean",
            expected_order=("C", "B", "A"),
        ),
    }
    payload = {
        "seeds": list(DEFAULT_STABILITY_SEEDS),
        "metrics_csv": str(metrics_path),
        "summary_csv": str(summary_path),
        "figure_png": str(figure_path),
        "thesis_figure_png": str(thesis_figure_path),
        "consistency": consistency,
        "runtime_seconds": round(time.time() - started, 2),
    }
    report_path = _write_json(payload, logs_dir / "run_stability_analysis_log.json")
    _log(f"Wrote stability log: {report_path}", log_path)
    return payload


if __name__ == "__main__":
    main()
