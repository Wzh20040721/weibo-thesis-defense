from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.evaluate import evaluate_binary_classifier, metrics_frame
from weibo_thesis.explain import (
    aggregate_xgboost_shap_summary,
    export_feature_importance_bar,
    export_tree_shap_summary,
    summarize_shap_feature_groups,
)
from weibo_thesis.features import FeaturePack, build_feature_sets
from weibo_thesis.labeling import build_labels, split_dataset
from weibo_thesis.models import TrainedModel, train_model_suite
from weibo_thesis.paths import project_paths
from weibo_thesis.plots import ensure_artifact_layout

MAIN_MODELS = ("A", "B", "C")
SUPPLEMENT_MODELS = ("RF", "LGBM")
EXTRA_MODELS = ("D", "E", "F", "G", "H")


def _matrix_for_feature_set(feature_pack: FeaturePack, feature_set: str):
    if feature_set == "A+B":
        return feature_pack.X_ab
    if feature_set == "A":
        return feature_pack.X_a
    if feature_set == "D":
        if feature_pack.X_d is None:
            raise ValueError("FeaturePack.X_d is missing but model requested feature set D.")
        return feature_pack.X_d
    if feature_set == "PACK":
        return feature_pack
    return feature_pack.X_a


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def _format_metric_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    return frame.to_string(index=False)


def _log_progress(message: str, log_path: Path | None = None) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _save_hot_label_distribution(labeled_df: pd.DataFrame, output_png: Path) -> Path:
    output_png.parent.mkdir(parents=True, exist_ok=True)
    counts = labeled_df["is_hot"].value_counts().reindex([0, 1], fill_value=0)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["非热门", "热门"], counts.tolist(), color=["#8fb996", "#f28f3b"])
    ax.set_title("热度标签分布")
    ax.set_ylabel("微博数量")
    for index, value in enumerate(counts.tolist()):
        ax.text(index, value, f"{int(value):,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _save_metric_bar_chart(metrics_df: pd.DataFrame, metric: str, output_png: Path, title: str) -> Path:
    output_png.parent.mkdir(parents=True, exist_ok=True)
    chart_df = metrics_df.sort_values(metric, ascending=False, kind="stable")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(chart_df["model_id"], chart_df[metric], color="#2a6f97")
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric)
    ax.set_title(title)
    for bar, value in zip(bars, chart_df[metric], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            float(value) + 0.02,
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _positive_class_scores(model: Any, X_test: Any) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X_test))
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test))
        if scores.ndim > 1:
            scores = scores[:, 0]
        return scores
    return np.asarray(model.predict(X_test), dtype=float)


def _save_pr_curve_comparison(
    trained_models: dict[str, TrainedModel],
    test_pack: FeaturePack,
    test_df: pd.DataFrame,
    output_png: Path,
    *,
    model_ids: tuple[str, ...],
) -> Path | None:
    y_true = np.asarray(test_df["is_hot"])
    if len(np.unique(y_true)) < 2:
        return None

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    plotted = 0
    for model_id in model_ids:
        trained = trained_models.get(model_id)
        if trained is None:
            continue
        X_test = _matrix_for_feature_set(test_pack, trained.feature_set)
        y_score = _positive_class_scores(trained.estimator, X_test)
        precision, recall, thresholds = precision_recall_curve(y_true, y_score)
        f1 = (2 * precision * recall) / np.clip((precision + recall), 1e-12, None)
        best_idx = int(np.nanargmax(f1))
        ax.plot(recall, precision, linewidth=2, label=model_id)
        ax.scatter(
            [float(recall[best_idx])],
            [float(precision[best_idx])],
            s=22,
            zorder=3,
        )
        plotted += 1

    if plotted <= 0:
        plt.close(fig)
        return None

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend(loc="lower left", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _save_yearly_hot_rate(labeled_df: pd.DataFrame, output_png: Path) -> Path | None:
    if "year" not in labeled_df.columns:
        return None

    trend = (
        labeled_df.groupby("year", dropna=False)["is_hot"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "hot_rate", "count": "post_count"})
        .reset_index()
    )
    trend = trend[trend["year"].notna()].copy()
    if trend.empty:
        return None

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(trend["year"], trend["hot_rate"], color="#bc4749", marker="o", linewidth=2)
    ax1.set_ylabel("热门比例", color="#bc4749")
    ax1.set_xlabel("年份")
    ax1.set_ylim(0, min(1.0, max(0.05, float(trend["hot_rate"].max()) * 1.2)))
    ax1.tick_params(axis="y", labelcolor="#bc4749")

    ax2 = ax1.twinx()
    ax2.bar(trend["year"], trend["post_count"], alpha=0.25, color="#577590")
    ax2.set_ylabel("微博数量", color="#577590")
    ax2.tick_params(axis="y", labelcolor="#577590")

    fig.suptitle("年度热门比例与样本规模")
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_png


def _label_summary_frame(
    labeled_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    weights: dict[str, float],
    label_threshold: float,
) -> pd.DataFrame:
    selection_quantile = float(labeled_df.attrs.get("selection_quantile", 0.8))
    selection_threshold = float(labeled_df.attrs.get("selection_threshold", 0.0))
    selection_subset_rows = int(labeled_df.attrs.get("selection_subset_rows", 0))
    label_quantile = float(labeled_df.attrs.get("label_quantile", 0.8))
    rows: list[dict[str, Any]] = [
        {"item": "rows_total", "value": int(len(labeled_df))},
        {"item": "rows_train", "value": int(len(train_df))},
        {"item": "rows_test", "value": int(len(test_df))},
        {"item": "interaction_selection_quantile", "value": selection_quantile},
        {"item": "interaction_selection_threshold", "value": selection_threshold},
        {"item": "interaction_selection_rows", "value": selection_subset_rows},
        {"item": "heat_label_quantile", "value": label_quantile},
        {"item": "hot_rate_total", "value": float(labeled_df["is_hot"].mean())},
        {"item": "hot_rate_train", "value": float(train_df["is_hot"].mean())},
        {"item": "hot_rate_test", "value": float(test_df["is_hot"].mean())},
        {"item": "heat_label_threshold", "value": float(label_threshold)},
    ]
    for column, weight in weights.items():
        rows.append({"item": f"entropy_weight_{column}", "value": float(weight)})
    return pd.DataFrame(rows)


def _evaluate_models(
    trained_models: dict[str, TrainedModel],
    train_pack: FeaturePack,
    test_pack: FeaturePack,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    y_train = train_df["is_hot"]
    y_test = test_df["is_hot"]

    for model_id, trained in trained_models.items():
        X_train = _matrix_for_feature_set(train_pack, trained.feature_set)
        X_test = _matrix_for_feature_set(test_pack, trained.feature_set)
        train_metrics = evaluate_binary_classifier(trained.estimator, X_train, y_train)
        test_metrics = evaluate_binary_classifier(trained.estimator, X_test, y_test)

        row: dict[str, Any] = {
            "model_id": model_id,
            "feature_set": trained.feature_set,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        }
        for metric_name, metric_value in train_metrics.items():
            row[f"train_{metric_name}"] = metric_value
        for metric_name, metric_value in test_metrics.items():
            row[f"test_{metric_name}"] = metric_value
        rows.append(row)

    return metrics_frame(rows)


def _feature_names_for_feature_set(feature_pack: FeaturePack, feature_set: str) -> list[str]:
    if feature_set == "A+B":
        return feature_pack.feature_names_ab
    if feature_set == "A":
        return feature_pack.feature_names_a
    if feature_set == "D":
        if feature_pack.feature_names_d is None:
            raise ValueError("FeaturePack.feature_names_d is missing but model requested feature set D.")
        return feature_pack.feature_names_d
    if feature_set == "PACK":
        return feature_pack.feature_names_ab
    return feature_pack.feature_names_a


def _export_shap_artifacts(
    trained_models: dict[str, TrainedModel],
    test_pack: FeaturePack,
    test_df: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> dict[str, Path]:
    shap_target = trained_models.get("C") or trained_models.get("B")
    if shap_target is None:
        raise ValueError("No XGBoost model available for SHAP export.")

    X_test = _matrix_for_feature_set(test_pack, shap_target.feature_set)
    feature_names = _feature_names_for_feature_set(test_pack, shap_target.feature_set)
    y_test = np.asarray(test_df["is_hot"], dtype=int)

    summary_df = aggregate_xgboost_shap_summary(
        shap_target.estimator,
        X_test,
        feature_names,
        labels=y_test,
    )
    summary_path = _write_csv(
        summary_df.reset_index(drop=True),
        tables_dir / "shap_summary_model_c.csv",
    )

    top_features_path = export_feature_importance_bar(
        summary_df,
        figures_dir / "shap_top_features_model_c.png",
        metric="mean_abs_shap",
        top_n=20,
        title=f"模型 {shap_target.model_id} 的 SHAP 重要性（Top 20）",
        x_label="mean |SHAP|",
    )

    feature_group_df = summarize_shap_feature_groups(summary_df)
    feature_group_path = _write_csv(
        feature_group_df,
        tables_dir / "shap_feature_group_summary.csv",
    )
    feature_group_fig = export_feature_importance_bar(
        feature_group_df.rename(columns={"feature_group": "feature"}),
        figures_dir / "shap_feature_group_importance.png",
        metric="mean_abs_shap_sum",
        top_n=max(1, len(feature_group_df)),
        title=f"模型 {shap_target.model_id} 的特征族贡献",
        x_label="sum(mean |SHAP|)",
    )

    sample_rows = min(500, X_test.shape[0])
    sample = X_test[:sample_rows]
    if hasattr(sample, "toarray"):
        sample = sample.toarray()
    shap_beeswarm_path = figures_dir / "shap_summary.png"
    export_tree_shap_summary(shap_target.estimator, sample, shap_beeswarm_path)

    top_features_csv = _write_csv(
        summary_df.head(20).reset_index(drop=True),
        tables_dir / "shap_top_features_model_c.csv",
    )

    return {
        "shap_summary_csv": summary_path,
        "shap_top_features_csv": top_features_csv,
        "shap_top_features_png": top_features_path,
        "shap_feature_group_summary_csv": feature_group_path,
        "shap_feature_group_importance_png": feature_group_fig,
        "shap_summary_png": shap_beeswarm_path,
    }


def _write_verification_report(
    report_path: Path,
    *,
    dataset_rows: int,
    dataset_columns: int,
    weights: dict[str, float],
    selection_quantile: float,
    selection_threshold: float,
    selection_subset_rows: int,
    label_quantile: float,
    label_threshold: float,
    metrics_df: pd.DataFrame,
    main_metrics_path: Path,
    supplement_metrics_path: Path,
    summary_path: Path,
    created_figures: list[Path],
    shap_path: Path | None,
    run_seconds: float,
    warnings: list[str],
) -> Path:
    best_main = metrics_df[metrics_df["model_id"].isin(MAIN_MODELS)].sort_values(
        "test_f1",
        ascending=False,
        kind="stable",
    )
    best_row = best_main.iloc[0] if not best_main.empty else None

    lines = [
        "# Task 8 Verification Report",
        "",
        f"- Dataset shape: {dataset_rows} rows x {dataset_columns} columns",
        f"- Interaction selection threshold (q={selection_quantile:.1f}): {selection_threshold:.6f} ({selection_subset_rows} rows)",
        f"- Heat label threshold (q={label_quantile:.1f}): {label_threshold:.6f}",
        f"- Runtime seconds: {run_seconds:.2f}",
        f"- Main metrics CSV: `{main_metrics_path}`",
        f"- Supplement metrics CSV: `{supplement_metrics_path}`",
        f"- Label summary CSV: `{summary_path}`",
    ]
    if best_row is not None:
        lines.append(
            f"- Best main model: {best_row['model_id']} (test_f1={best_row['test_f1']:.4f}, "
            f"test_roc_auc={best_row['test_roc_auc']:.4f})"
        )
    lines.extend(
        [
            "",
            "## Entropy Weights",
            "",
        ]
    )
    for column, weight in weights.items():
        lines.append(f"- {column}: {weight:.6f}")

    lines.extend(
        [
            "",
            "## Test Metrics",
            "",
            "```text",
            _format_metric_table(
                metrics_df[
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
                ]
            ),
            "```",
            "",
            "## Figures",
            "",
        ]
    )
    for figure_path in created_figures:
        lines.append(f"- `{figure_path}`")
    if shap_path is not None:
        lines.append(f"- `{shap_path}`")

    if warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in warnings:
            lines.append(f"- {warning}")

    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full experiment pipeline.")
    parser.add_argument(
        "--no-feature-cache",
        action="store_true",
        help="Disable feature cache reads/writes and rebuild feature matrices from scratch.",
    )
    return parser


def main(*, no_feature_cache: bool = False) -> dict[str, Any]:
    started = time.time()
    paths = project_paths()
    feature_cache_dir = None if no_feature_cache else getattr(paths, "feature_cache_dir", None)
    layout = ensure_artifact_layout(paths.output_dir)
    tables_dir = layout["tables_dir"]
    figures_dir = layout["figures_dir"]
    logs_dir = layout["logs_dir"]
    progress_log_path = logs_dir / "run_full_experiment_progress.log"
    progress_log_path.write_text("", encoding="utf-8")
    if no_feature_cache:
        _log_progress("Feature cache disabled via CLI flag", progress_log_path)

    _log_progress(f"Loading dataset from {paths.raw_csv}", progress_log_path)
    raw_df = load_raw_weibo_csv(paths.raw_csv)
    _log_progress(f"Loaded dataset: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns", progress_log_path)

    _log_progress("Building entropy-weighted labels from the high-interaction calibration subset", progress_log_path)
    labeled_df, weights, threshold = build_labels(
        raw_df,
        selection_quantile=0.8,
        label_quantile=0.8,
    )
    selection_quantile = float(labeled_df.attrs.get("selection_quantile", 0.8))
    selection_threshold = float(labeled_df.attrs.get("selection_threshold", 0.0))
    selection_subset_rows = int(labeled_df.attrs.get("selection_subset_rows", 0))
    label_quantile = float(labeled_df.attrs.get("label_quantile", 0.8))
    _log_progress(
        "Built labels with "
        f"selection_q={selection_quantile:.1f}, selection_threshold={selection_threshold:.6f}, "
        f"label_q={label_quantile:.1f}, label_threshold={threshold:.6f}",
        progress_log_path,
    )

    _log_progress("Splitting train/test dataset", progress_log_path)
    train_df, test_df = split_dataset(labeled_df, target_column="is_hot", test_size=0.2, random_state=42)
    _log_progress(f"Train/test sizes: {len(train_df)}/{len(test_df)}", progress_log_path)

    _log_progress("Building feature set A / A+B / D for training split", progress_log_path)
    train_feature_kwargs: dict[str, Any] = {}
    if feature_cache_dir is not None:
        train_feature_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "run_full_experiment_train",
        }
    train_pack = build_feature_sets(train_df, fit=True, build_d=True, **train_feature_kwargs)
    _log_progress(
        f"Built training features: A={train_pack.X_a.shape}, A+B={train_pack.X_ab.shape}, "
        f"D={(train_pack.X_d.shape if train_pack.X_d is not None else None)}",
        progress_log_path,
    )

    _log_progress("Transforming feature set A / A+B / D for test split", progress_log_path)
    test_feature_kwargs: dict[str, Any] = {}
    if feature_cache_dir is not None:
        test_feature_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "run_full_experiment_test",
        }
    test_pack = build_feature_sets(
        test_df,
        fit=False,
        vectorizer=train_pack.vectorizer,
        text_svd=train_pack.text_svd,
        build_d=True,
        **test_feature_kwargs,
    )
    _log_progress(
        f"Built test features: A={test_pack.X_a.shape}, A+B={test_pack.X_ab.shape}, "
        f"D={(test_pack.X_d.shape if test_pack.X_d is not None else None)}",
        progress_log_path,
    )

    _log_progress("Training model suite: A/B/C + D/E/F/G/H", progress_log_path)
    # For the D/E/F/G/H comparison experiment we keep the main baselines and extra models.
    # Supplement models (RF/LGBM) can be re-enabled if needed, but they add substantial runtime.
    include_models = MAIN_MODELS + EXTRA_MODELS
    trained_models = train_model_suite(train_pack, train_df["is_hot"], include=include_models)
    _log_progress(f"Finished training models: {', '.join(trained_models)}", progress_log_path)

    _log_progress("Evaluating trained models", progress_log_path)
    metrics_df = _evaluate_models(trained_models, train_pack, test_pack, train_df, test_df)
    _log_progress("Finished model evaluation", progress_log_path)

    main_metrics_path = _write_csv(
        metrics_df[metrics_df["model_id"].isin(MAIN_MODELS)].reset_index(drop=True),
        tables_dir / "main_metrics.csv",
    )
    supplement_metrics_path = _write_csv(
        metrics_df[metrics_df["model_id"].isin(SUPPLEMENT_MODELS)].reset_index(drop=True),
        tables_dir / "supplement_metrics.csv",
    )
    extra_metrics_path = _write_csv(
        metrics_df[metrics_df["model_id"].isin(EXTRA_MODELS)].reset_index(drop=True),
        tables_dir / "extra_models_metrics.csv",
    )
    all_metrics_path = _write_csv(
        metrics_df.reset_index(drop=True),
        tables_dir / "all_models_metrics.csv",
    )
    summary_path = _write_csv(
        _label_summary_frame(labeled_df, train_df, test_df, weights, threshold),
        tables_dir / "label_summary.csv",
    )
    _log_progress("Wrote metric and label summary tables", progress_log_path)

    _log_progress("Rendering result figures", progress_log_path)
    core_metrics_df = metrics_df[metrics_df["model_id"].isin(MAIN_MODELS + SUPPLEMENT_MODELS)].copy()
    extra_only_df = metrics_df[metrics_df["model_id"].isin(EXTRA_MODELS)].copy()
    created_figures = [
        _save_hot_label_distribution(labeled_df, figures_dir / "hot_label_distribution.png"),
        _save_metric_bar_chart(metrics_df, "test_f1", figures_dir / "test_f1_scores.png", "各模型测试集 F1"),
        _save_metric_bar_chart(metrics_df, "test_roc_auc", figures_dir / "test_roc_auc_scores.png", "各模型测试集 ROC-AUC"),
    ]
    if not extra_only_df.empty:
        created_figures.extend(
            [
                _save_metric_bar_chart(
                    extra_only_df,
                    "test_f1",
                    figures_dir / "test_f1_scores_extra_models.png",
                    "D/E/F/G/H models test-set F1",
                ),
                _save_metric_bar_chart(
                    extra_only_df,
                    "test_roc_auc",
                    figures_dir / "test_roc_auc_scores_extra_models.png",
                    "D/E/F/G/H models test-set ROC-AUC",
                ),
                _save_metric_bar_chart(
                    extra_only_df,
                    "test_pr_auc",
                    figures_dir / "test_pr_auc_scores_extra_models.png",
                    "D/E/F/G/H models test-set PR-AUC",
                ),
            ]
        )
    pr_curve_path = _save_pr_curve_comparison(
        trained_models,
        test_pack,
        test_df,
        figures_dir / "pr_curve_comparison.png",
        model_ids=MAIN_MODELS + EXTRA_MODELS,
    )
    if pr_curve_path is not None:
        created_figures.append(pr_curve_path)
    yearly_hot_rate_path = _save_yearly_hot_rate(labeled_df, figures_dir / "yearly_hot_rate.png")
    if yearly_hot_rate_path is not None:
        created_figures.append(yearly_hot_rate_path)
    _log_progress(f"Rendered {len(created_figures)} core figures", progress_log_path)

    warnings: list[str] = []
    _log_progress("Running SHAP summary export", progress_log_path)
    try:
        shap_artifacts = _export_shap_artifacts(
            trained_models,
            test_pack,
            test_df,
            tables_dir,
            figures_dir,
        )
    except Exception as exc:  # pragma: no cover - exercised in real runs
        shap_artifacts = {}
        shap_warning = f"SHAP export failed: {exc}"
        warnings.append(shap_warning)
        _log_progress(shap_warning, progress_log_path)
    else:
        _log_progress(
            "Wrote SHAP artifacts: "
            + ", ".join(f"{name}={path}" for name, path in shap_artifacts.items()),
            progress_log_path,
        )
        created_figures.extend(
            [
                shap_artifacts["shap_top_features_png"],
                shap_artifacts["shap_feature_group_importance_png"],
            ]
        )

    run_seconds = time.time() - started
    report_path = _write_verification_report(
        paths.output_dir / "verification_report.md",
        dataset_rows=int(raw_df.shape[0]),
        dataset_columns=int(raw_df.shape[1]),
        weights=weights,
        selection_quantile=selection_quantile,
        selection_threshold=selection_threshold,
        selection_subset_rows=selection_subset_rows,
        label_quantile=label_quantile,
        label_threshold=threshold,
        metrics_df=metrics_df,
        main_metrics_path=main_metrics_path,
        supplement_metrics_path=supplement_metrics_path,
        summary_path=summary_path,
        created_figures=created_figures,
        shap_path=shap_artifacts.get("shap_summary_png"),
        run_seconds=run_seconds,
        warnings=warnings,
    )
    _log_progress(f"Wrote verification report: {report_path}", progress_log_path)

    best_model = metrics_df.sort_values("test_f1", ascending=False, kind="stable").iloc[0]
    log_payload = {
        "dataset_rows": int(raw_df.shape[0]),
        "dataset_columns": int(raw_df.shape[1]),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "selection_quantile": selection_quantile,
        "selection_threshold": selection_threshold,
        "selection_subset_rows": selection_subset_rows,
        "label_quantile": label_quantile,
        "threshold": threshold,
        "weights": weights,
        "runtime_seconds": run_seconds,
        "best_model": {
            "model_id": str(best_model["model_id"]),
            "feature_set": str(best_model["feature_set"]),
            "test_f1": float(best_model["test_f1"]),
            "test_roc_auc": float(best_model["test_roc_auc"]),
        },
        "artifacts": {
            "main_metrics_csv": str(main_metrics_path),
            "supplement_metrics_csv": str(supplement_metrics_path),
            "label_summary_csv": str(summary_path),
            "verification_report_md": str(report_path),
            "figures": [str(path) for path in created_figures],
            "shap_summary_csv": str(shap_artifacts["shap_summary_csv"]) if "shap_summary_csv" in shap_artifacts else None,
            "shap_top_features_csv": str(shap_artifacts["shap_top_features_csv"]) if "shap_top_features_csv" in shap_artifacts else None,
            "shap_top_features_png": str(shap_artifacts["shap_top_features_png"]) if "shap_top_features_png" in shap_artifacts else None,
            "shap_feature_group_summary_csv": str(shap_artifacts["shap_feature_group_summary_csv"]) if "shap_feature_group_summary_csv" in shap_artifacts else None,
            "shap_feature_group_importance_png": str(shap_artifacts["shap_feature_group_importance_png"]) if "shap_feature_group_importance_png" in shap_artifacts else None,
            "shap_summary_png": str(shap_artifacts["shap_summary_png"]) if "shap_summary_png" in shap_artifacts else None,
        },
        "warnings": warnings,
    }
    log_path = _write_json(log_payload, logs_dir / "run_full_experiment_log.json")
    _log_progress(f"Wrote structured run log: {log_path}", progress_log_path)

    print(f"loaded dataset: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    print(f"train/test split: {len(train_df)}/{len(test_df)}")
    print(f"wrote main metrics: {main_metrics_path}")
    print(f"wrote supplement metrics: {supplement_metrics_path}")
    print(f"wrote extra model metrics: {extra_metrics_path}")
    print(f"wrote all model metrics: {all_metrics_path}")
    print(f"wrote label summary: {summary_path}")
    print(f"wrote verification report: {report_path}")
    print(f"wrote run log: {log_path}")
    if shap_artifacts:
        print(f"wrote SHAP summary: {shap_artifacts['shap_summary_png']}")
        print(f"wrote SHAP summary CSV: {shap_artifacts['shap_summary_csv']}")
        print(f"wrote SHAP top-features CSV: {shap_artifacts['shap_top_features_csv']}")
        print(f"wrote SHAP top-features figure: {shap_artifacts['shap_top_features_png']}")
        print(f"wrote SHAP feature-group CSV: {shap_artifacts['shap_feature_group_summary_csv']}")
        print(f"wrote SHAP feature-group figure: {shap_artifacts['shap_feature_group_importance_png']}")
    for warning in warnings:
        print(f"warning: {warning}")

    return log_payload


if __name__ == "__main__":
    cli_args = _build_arg_parser().parse_args()
    main(no_feature_cache=cli_args.no_feature_cache)
