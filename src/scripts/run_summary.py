#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate summary comparison plots from multiple experiment results.

Usage:
    python run_summary.py
    python run_summary.py --results-dir experiments/results
    python run_summary.py --output-dir experiments/summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score


def load_experiment_data(exp_dir: Path) -> dict | None:
    """Load test data from a single experiment directory.

    Args:
        exp_dir: Path to experiment run directory

    Returns:
        Dictionary with y_true, y_score, metrics, config or None if invalid
    """
    data_dir = exp_dir / "data"
    metrics_dir = exp_dir / "metrics"
    configs_dir = exp_dir / "configs"

    if not data_dir.exists() or not metrics_dir.exists():
        return None

    try:
        X_test = sparse.load_npz(data_dir / "X_test.npz")
        y_true = np.load(data_dir / "y_test.npy")
        y_score = np.load(data_dir / "y_score.npy")

        metrics_file = metrics_dir / "evaluation_metrics.csv"
        if metrics_file.exists():
            metrics_df = pd.read_csv(metrics_file)
            metrics = metrics_df.to_dict(orient="records")[0] if len(metrics_df) > 0 else {}
        else:
            metrics = {}

        config_file = configs_dir / "experiment_config.yaml"
        if config_file.exists():
            import yaml
            with open(config_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            model_name = config.get("model", {}).get("name", "unknown")
            experiment_name = config.get("experiment_name", exp_dir.parent.name)
        else:
            model_name = "unknown"
            experiment_name = exp_dir.parent.name

        return {
            "y_true": y_true,
            "y_score": y_score,
            "metrics": metrics,
            "model_name": model_name,
            "experiment_name": experiment_name,
            "label": f"{experiment_name}",
        }
    except Exception as e:
        print(f"Warning: Failed to load {exp_dir}: {e}")
        return None


def load_all_experiments(results_dir: Path) -> list[dict]:
    """Load data from all experiment directories.

    Args:
        results_dir: Path to results directory containing experiment folders

    Returns:
        List of experiment data dictionaries
    """
    experiments = []

    for exp_folder in sorted(results_dir.iterdir()):
        if not exp_folder.is_dir():
            continue

        for run_dir in sorted(exp_folder.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue

            data = load_experiment_data(run_dir)
            if data is not None:
                experiments.append(data)
                break

    return experiments


def plot_roc_comparison(experiments: list[dict], output_path: Path) -> None:
    """Plot ROC curves for all experiments.

    Args:
        experiments: List of experiment data
        output_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))

    for i, exp in enumerate(experiments):
        y_true = exp["y_true"]
        y_score = exp["y_score"]

        if len(np.unique(y_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f"{exp['label']} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Comparison", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_pr_comparison(experiments: list[dict], output_path: Path) -> None:
    """Plot Precision-Recall curves for all experiments.

    Args:
        experiments: List of experiment data
        output_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))

    for i, exp in enumerate(experiments):
        y_true = exp["y_true"]
        y_score = exp["y_score"]

        if len(np.unique(y_true)) < 2:
            continue

        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_auc = average_precision_score(y_true, y_score)

        ax.plot(recall, precision, color=colors[i], lw=2,
                label=f"{exp['label']} (AP = {pr_auc:.4f})")

    baseline = experiments[0]["y_true"].mean() if len(experiments) > 0 else 0
    ax.axhline(y=baseline, color="gray", lw=1, linestyle="--",
               label=f"Baseline ({baseline:.4f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve Comparison", fontsize=14)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_metrics_comparison(experiments: list[dict], output_path: Path) -> None:
    """Plot metrics comparison bar chart.

    Args:
        experiments: List of experiment data
        output_path: Path to save the plot
    """
    metric_names = ["test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]

    labels = [exp["label"] for exp in experiments]
    metrics_data = {name: [] for name in metric_names}

    for exp in experiments:
        for name in metric_names:
            value = exp["metrics"].get(name, 0)
            metrics_data[name].append(value if not np.isnan(value) else 0)

    n_metrics = len(metric_names)
    n_experiments = len(experiments)
    bar_width = 0.12
    x = np.arange(n_experiments)

    fig, ax = plt.subplots(figsize=(max(10, n_experiments * 2), 8))

    for i, name in enumerate(metric_names):
        offset = (i - n_metrics / 2 + 0.5) * bar_width
        display_name = name.replace("test_", "").replace("_", " ").title()
        ax.bar(x + offset, metrics_data[name], bar_width, label=display_name)

    ax.set_xlabel("Experiment", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Metrics Comparison", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def save_summary_table(experiments: list[dict], output_path: Path) -> None:
    """Save summary metrics table as CSV.

    Args:
        experiments: List of experiment data
        output_path: Path to save the CSV
    """
    rows = []
    for exp in experiments:
        row = {
            "experiment": exp["label"],
            "model": exp["model_name"],
        }
        row.update(exp["metrics"])
        rows.append(row)

    df = pd.DataFrame(rows)

    column_order = ["experiment", "model", "test_precision", "test_recall", "test_f1",
                    "test_roc_auc", "test_pr_auc", "test_precision_at_top5pct",
                    "test_precision_at_top10pct"]
    existing_cols = [c for c in column_order if c in df.columns]
    other_cols = [c for c in df.columns if c not in column_order]
    df = df[existing_cols + other_cols]

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate summary comparison plots from experiment results",
    )
    parser.add_argument(
        "--results-dir", "-r",
        type=Path,
        default=Path("experiments/results"),
        help="Directory containing experiment results",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("experiments/summary"),
        help="Directory to save summary plots",
    )
    parser.add_argument(
        "--pattern", "-p",
        type=str,
        default="*",
        help="Glob pattern to filter experiment folders",
    )

    args = parser.parse_args()

    results_dir = args.results_dir
    output_dir = args.output_dir

    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading experiments from: {results_dir}")
    experiments = load_all_experiments(results_dir)

    if not experiments:
        print("Error: No valid experiment data found")
        return 1

    print(f"Found {len(experiments)} experiments")

    print("\nGenerating comparison plots...")
    plot_roc_comparison(experiments, output_dir / "roc_comparison.png")
    plot_pr_comparison(experiments, output_dir / "pr_comparison.png")
    plot_metrics_comparison(experiments, output_dir / "metrics_comparison.png")
    save_summary_table(experiments, output_dir / "summary_table.csv")

    print(f"\nSummary saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    exit(main())
