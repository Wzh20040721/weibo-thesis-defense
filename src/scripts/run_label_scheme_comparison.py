from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.evaluate import evaluate_binary_classifier, metrics_frame
from weibo_thesis.features import FeaturePack, build_feature_sets
from weibo_thesis.labeling import build_labels, build_top5_labels, split_dataset
from weibo_thesis.models import (
    TrainedModel,
    fixed_top5_sensitivity_config,
    train_model_suite,
    train_model_suite_top5_sensitivity,
)
from weibo_thesis.paths import project_paths

ALL_MODELS = ("A", "B", "C", "D", "E", "F", "G", "H", "RF", "LGBM")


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
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _prepare_scheme_frame(df: pd.DataFrame, label_column: str) -> pd.DataFrame:
    prepared = df.copy()
    prepared["is_hot"] = prepared[label_column].astype(int)
    return prepared


def _assert_binary_label_split(df: pd.DataFrame, *, scheme: str, split: str) -> None:
    classes = sorted({int(value) for value in pd.Series(df["is_hot"]).dropna().unique().tolist()})
    if classes != [0, 1]:
        raise ValueError(
            f"{scheme} label {split} split must contain both classes [0, 1] before training/evaluation; "
            f"found classes={classes!r}."
        )


def _evaluate_models(
    trained_models: dict[str, TrainedModel],
    train_pack: FeaturePack,
    test_pack: FeaturePack,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    scheme: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    y_train = train_df["is_hot"]
    y_test = test_df["is_hot"]

    for model_id, trained in trained_models.items():
        X_train = _matrix_for_feature_set(train_pack, trained.feature_set)
        X_test = _matrix_for_feature_set(test_pack, trained.feature_set)
        train_metrics = evaluate_binary_classifier(trained.estimator, X_train, y_train)
        test_metrics = evaluate_binary_classifier(trained.estimator, X_test, y_test)

        train_accuracy = float(accuracy_score(y_train, trained.estimator.predict(X_train)))
        test_accuracy = float(accuracy_score(y_test, trained.estimator.predict(X_test)))

        row: dict[str, Any] = {
            "scheme": scheme,
            "model_id": model_id,
            "feature_set": trained.feature_set,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
        }
        for metric_name, metric_value in train_metrics.items():
            row[f"train_{metric_name}"] = metric_value
        for metric_name, metric_value in test_metrics.items():
            row[f"test_{metric_name}"] = metric_value
        rows.append(row)

    return metrics_frame(rows)


def _label_distribution_frame(
    *,
    old_total: pd.DataFrame,
    old_train: pd.DataFrame,
    old_test: pd.DataFrame,
    new_total: pd.DataFrame,
    new_train: pd.DataFrame,
    new_test: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for scheme, split, frame in (
        ("old", "total", old_total),
        ("old", "train", old_train),
        ("old", "test", old_test),
        ("new", "total", new_total),
        ("new", "train", new_train),
        ("new", "test", new_test),
    ):
        total = max(1, len(frame))
        counts = frame["is_hot"].value_counts().reindex([0, 1], fill_value=0)
        for label_value, count in counts.items():
            rows.append(
                {
                    "scheme": scheme,
                    "split": split,
                    "label": "high" if int(label_value) == 1 else "normal",
                    "label_value": int(label_value),
                    "count": int(count),
                    "rate": float(count / total),
                }
            )

    return pd.DataFrame(rows)


def _thresholds_weights_frame(
    *,
    old_weights: dict[str, float],
    old_threshold: float,
    old_attrs: dict[str, Any],
    new_weights: dict[str, float],
    new_threshold: float,
    new_attrs: dict[str, Any],
    fixed_config: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "scheme": "old",
            "group": "threshold",
            "item": "selection_quantile",
            "value": float(old_attrs.get("selection_quantile", 0.8)),
        },
        {
            "scheme": "old",
            "group": "threshold",
            "item": "selection_threshold",
            "value": float(old_attrs.get("selection_threshold", 0.0)),
        },
        {
            "scheme": "old",
            "group": "threshold",
            "item": "label_quantile",
            "value": float(old_attrs.get("label_quantile", 0.8)),
        },
        {
            "scheme": "old",
            "group": "threshold",
            "item": "label_threshold",
            "value": float(old_threshold),
        },
        {
            "scheme": "new",
            "group": "threshold",
            "item": "interaction_quantile",
            "value": float(new_attrs.get("new_interaction_quantile", 0.95)),
        },
        {
            "scheme": "new",
            "group": "threshold",
            "item": "interaction_threshold",
            "value": float(new_attrs.get("new_interaction_threshold", 0.0)),
        },
        {
            "scheme": "new",
            "group": "threshold",
            "item": "label_quantile",
            "value": float(new_attrs.get("new_label_quantile", 0.95)),
        },
        {
            "scheme": "new",
            "group": "threshold",
            "item": "label_threshold",
            "value": float(new_threshold),
        },
    ]

    for column, weight in old_weights.items():
        rows.append({"scheme": "old", "group": "entropy_weight", "item": column, "value": float(weight)})
    for column, weight in new_weights.items():
        rows.append({"scheme": "new", "group": "entropy_weight", "item": column, "value": float(weight)})
    for item in ("positive_rate", "negative_rate", "positive_class_weight", "negative_class_weight", "scale_pos_weight"):
        rows.append({"scheme": "new", "group": "fixed_5pct_sensitivity", "item": item, "value": float(fixed_config[item])})

    return pd.DataFrame(rows)


def _comparison_pivot_frame(master_metrics: pd.DataFrame) -> pd.DataFrame:
    test_metrics = master_metrics[
        [
            "scheme",
            "model_id",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
        ]
    ].copy()
    pivot = test_metrics.pivot(index="model_id", columns="scheme")
    pivot.columns = [f"{metric}_{scheme}" for metric, scheme in pivot.columns]
    pivot = pivot.reset_index()

    if {"test_f1_old", "test_f1_new"}.issubset(pivot.columns):
        pivot["delta_test_f1_new_minus_old"] = pivot["test_f1_new"] - pivot["test_f1_old"]
    if {"test_roc_auc_old", "test_roc_auc_new"}.issubset(pivot.columns):
        pivot["delta_test_roc_auc_new_minus_old"] = pivot["test_roc_auc_new"] - pivot["test_roc_auc_old"]
    if {"test_pr_auc_old", "test_pr_auc_new"}.issubset(pivot.columns):
        pivot["delta_test_pr_auc_new_minus_old"] = pivot["test_pr_auc_new"] - pivot["test_pr_auc_old"]

    return pivot.sort_values("model_id", kind="stable").reset_index(drop=True)


def _table_markdown(title: str, frame: pd.DataFrame) -> str:
    if frame.empty:
        return f"## {title}\n\n(empty)\n"
    try:
        table = frame.to_markdown(index=False)
    except ImportError:
        headers = [str(column) for column in frame.columns]
        separator = ["---"] * len(headers)
        rows = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in frame.itertuples(index=False, name=None):
            rows.append("| " + " | ".join(str(value) for value in row) + " |")
        table = "\n".join(rows)
    return f"## {title}\n\n{table}\n"


def _summary_markdown(
    *,
    labeled_csv: Path,
    master_metrics_csv: Path,
    thresholds_weights_csv: Path,
    label_distribution_csv: Path,
    comparison_pivot_csv: Path,
    master_metrics: pd.DataFrame,
    thresholds_weights: pd.DataFrame,
    label_distribution: pd.DataFrame,
    comparison_pivot: pd.DataFrame,
) -> str:
    sections = [
        "# Label Scheme Comparison",
        "",
        f"- Labeled CSV: `{labeled_csv}`",
        f"- Master metrics CSV: `{master_metrics_csv}`",
        f"- Thresholds/weights CSV: `{thresholds_weights_csv}`",
        f"- Label distribution CSV: `{label_distribution_csv}`",
        f"- Comparison pivot CSV: `{comparison_pivot_csv}`",
        "",
        _table_markdown("Master Metrics", master_metrics),
        _table_markdown("Thresholds And Weights", thresholds_weights),
        _table_markdown("Label Distribution", label_distribution),
        _table_markdown("Comparison Pivot", comparison_pivot),
    ]
    return "\n".join(sections).rstrip() + "\n"


def run_label_scheme_comparison(
    *,
    raw_csv: str | Path | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Path]:
    started = time.time()
    paths = project_paths()
    raw_csv_path = Path(raw_csv) if raw_csv is not None else paths.raw_csv
    experiment_root = (
        Path(output_root)
        if output_root is not None
        else paths.output_dir / "label_scheme_comparison"
    )
    tables_dir = experiment_root / "tables"
    logs_dir = experiment_root / "logs"
    figures_dir = experiment_root / "figures"
    data_dir = experiment_root / "data"
    for directory in (tables_dir, logs_dir, figures_dir, data_dir):
        directory.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_weibo_csv(raw_csv_path)
    old_labeled, old_weights, old_threshold = build_labels(raw_df)
    new_labeled, new_weights, new_threshold = build_top5_labels(raw_df)

    combined = old_labeled.copy()
    for column in (
        "interaction_total",
        "new_weight_retweet",
        "new_weight_comment",
        "new_weight_star",
        "new_heat_score",
        "new_heat_label",
    ):
        combined[column] = new_labeled[column]

    combined.attrs.update(old_labeled.attrs)
    combined.attrs.update(new_labeled.attrs)

    labeled_csv = _write_csv(combined, data_dir / "weibo_with_label_scheme_comparison.csv")

    split_base = combined.copy()
    train_base, test_base = split_dataset(split_base, target_column="is_hot", test_size=0.2, random_state=42)
    train_index = train_base.index
    test_index = test_base.index

    old_train = _prepare_scheme_frame(combined.loc[train_index].copy(), "is_hot")
    old_test = _prepare_scheme_frame(combined.loc[test_index].copy(), "is_hot")
    new_train = _prepare_scheme_frame(combined.loc[train_index].copy(), "new_heat_label")
    new_test = _prepare_scheme_frame(combined.loc[test_index].copy(), "new_heat_label")

    _assert_binary_label_split(old_train, scheme="old", split="train")
    _assert_binary_label_split(old_test, scheme="old", split="test")
    _assert_binary_label_split(new_train, scheme="new", split="train")
    _assert_binary_label_split(new_test, scheme="new", split="test")

    print(f"old label threshold: {old_threshold:.6f}", flush=True)
    print(f"new label threshold: {new_threshold:.6f}", flush=True)
    print(f"old entropy weights: {old_weights}", flush=True)
    print(f"new entropy weights: {new_weights}", flush=True)

    fixed_config = fixed_top5_sensitivity_config()
    print(f"fixed 5% sensitivity config: {fixed_config}", flush=True)
    print(
        "label counts (old total/train/test): "
        f"{old_train['is_hot'].sum() + old_test['is_hot'].sum()}/{old_train['is_hot'].sum()}/{old_test['is_hot'].sum()} high",
        flush=True,
    )
    print(
        "label counts (new total/train/test): "
        f"{new_train['is_hot'].sum() + new_test['is_hot'].sum()}/{new_train['is_hot'].sum()}/{new_test['is_hot'].sum()} high",
        flush=True,
    )

    train_pack = build_feature_sets(old_train, fit=True, build_d=True)
    test_pack = build_feature_sets(
        old_test,
        fit=False,
        vectorizer=train_pack.vectorizer,
        text_svd=train_pack.text_svd,
        build_d=True,
    )

    old_models = train_model_suite(train_pack, old_train["is_hot"], include=ALL_MODELS)
    new_models = train_model_suite_top5_sensitivity(train_pack, new_train["is_hot"], include=ALL_MODELS)

    old_metrics = _evaluate_models(old_models, train_pack, test_pack, old_train, old_test, scheme="old")
    new_metrics = _evaluate_models(new_models, train_pack, test_pack, new_train, new_test, scheme="new")
    master_metrics = pd.concat([old_metrics, new_metrics], ignore_index=True)

    thresholds_weights = _thresholds_weights_frame(
        old_weights=old_weights,
        old_threshold=old_threshold,
        old_attrs=old_labeled.attrs,
        new_weights=new_weights,
        new_threshold=new_threshold,
        new_attrs=new_labeled.attrs,
        fixed_config=fixed_config,
    )
    label_distribution = _label_distribution_frame(
        old_total=_prepare_scheme_frame(combined.copy(), "is_hot"),
        old_train=old_train,
        old_test=old_test,
        new_total=_prepare_scheme_frame(combined.copy(), "new_heat_label"),
        new_train=new_train,
        new_test=new_test,
    )
    comparison_pivot = _comparison_pivot_frame(master_metrics)

    master_metrics_csv = _write_csv(master_metrics, tables_dir / "master_metrics.csv")
    thresholds_weights_csv = _write_csv(thresholds_weights, tables_dir / "thresholds_weights_summary.csv")
    label_distribution_csv = _write_csv(label_distribution, tables_dir / "label_distribution.csv")
    comparison_pivot_csv = _write_csv(comparison_pivot, tables_dir / "comparison_pivot.csv")

    summary_markdown = experiment_root / "label_scheme_comparison_summary.md"
    summary_markdown.write_text(
        _summary_markdown(
            labeled_csv=labeled_csv,
            master_metrics_csv=master_metrics_csv,
            thresholds_weights_csv=thresholds_weights_csv,
            label_distribution_csv=label_distribution_csv,
            comparison_pivot_csv=comparison_pivot_csv,
            master_metrics=master_metrics,
            thresholds_weights=thresholds_weights,
            label_distribution=label_distribution,
            comparison_pivot=comparison_pivot,
        ),
        encoding="utf-8",
    )

    log_payload = {
        "raw_csv": str(raw_csv_path),
        "output_root": str(experiment_root),
        "train_rows": int(len(train_index)),
        "test_rows": int(len(test_index)),
        "runtime_seconds": time.time() - started,
        "artifacts": {
            "labeled_csv": str(labeled_csv),
            "master_metrics_csv": str(master_metrics_csv),
            "thresholds_weights_csv": str(thresholds_weights_csv),
            "label_distribution_csv": str(label_distribution_csv),
            "comparison_pivot_csv": str(comparison_pivot_csv),
            "summary_markdown": str(summary_markdown),
        },
    }
    log_json = _write_json(log_payload, logs_dir / "run_label_scheme_comparison_log.json")

    print(f"labeled csv: {labeled_csv}", flush=True)
    print(f"master metrics csv: {master_metrics_csv}", flush=True)
    print(f"thresholds/weights csv: {thresholds_weights_csv}", flush=True)
    print(f"label distribution csv: {label_distribution_csv}", flush=True)
    print(f"comparison pivot csv: {comparison_pivot_csv}", flush=True)
    print(f"summary markdown: {summary_markdown}", flush=True)
    print(f"log json: {log_json}", flush=True)

    return {
        "labeled_csv": labeled_csv,
        "master_metrics_csv": master_metrics_csv,
        "thresholds_weights_csv": thresholds_weights_csv,
        "label_distribution_csv": label_distribution_csv,
        "comparison_pivot_csv": comparison_pivot_csv,
        "summary_markdown": summary_markdown,
        "log_json": log_json,
    }


def main() -> dict[str, Path]:
    return run_label_scheme_comparison()


if __name__ == "__main__":
    main()
