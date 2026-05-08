from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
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
import shap
from scipy import sparse
from sklearn.metrics import f1_score, precision_score, recall_score
from xgboost import DMatrix

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.evaluate import evaluate_binary_classifier
from weibo_thesis.features import FeaturePack, build_feature_sets
from weibo_thesis.labeling import build_labels, split_dataset
from weibo_thesis.models import TrainedModel, train_model_suite


TABLE_FILES = OrderedDict(
    [
        ("chapter5_01_model_config_summary", "chapter5_01_model_config_summary.csv"),
        ("chapter5_02_ablation_metrics", "chapter5_02_ablation_metrics.csv"),
        ("chapter5_03_ablation_delta_summary", "chapter5_03_ablation_delta_summary.csv"),
        ("chapter5_04_local_shap_case_examples", "chapter5_04_local_shap_case_examples.csv"),
        ("chapter5_05_top_errors_summary", "chapter5_05_top_errors_summary.csv"),
        ("chapter5_06_threshold_sensitivity", "chapter5_06_threshold_sensitivity.csv"),
    ]
)

FIGURE_FILES = OrderedDict(
    [
        ("chapter5_fig_01_ablation_f1", "chapter5_fig_01_ablation_f1.png"),
        ("chapter5_fig_02_ablation_roc_auc", "chapter5_fig_02_ablation_roc_auc.png"),
        ("chapter5_fig_03_ablation_pr_auc", "chapter5_fig_03_ablation_pr_auc.png"),
        (
            "chapter5_fig_04_threshold_sensitivity_model_c",
            "chapter5_fig_04_threshold_sensitivity_model_c.png",
        ),
        (
            "chapter5_fig_05_threshold_sensitivity_model_d",
            "chapter5_fig_05_threshold_sensitivity_model_d.png",
        ),
        ("chapter5_fig_06_shap_waterfall_case_01", "chapter5_fig_06_shap_waterfall_case_01.png"),
        ("chapter5_fig_07_shap_waterfall_case_02", "chapter5_fig_07_shap_waterfall_case_02.png"),
        ("chapter5_fig_08_shap_waterfall_case_03", "chapter5_fig_08_shap_waterfall_case_03.png"),
        ("chapter5_fig_09_shap_waterfall_case_04", "chapter5_fig_09_shap_waterfall_case_04.png"),
    ]
)


def _log(message: str, progress_log_path: Path | None = None) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    if progress_log_path is not None:
        progress_log_path.parent.mkdir(parents=True, exist_ok=True)
        with progress_log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _ensure_dirs(base_dir: Path) -> dict[str, Path]:
    tables = base_dir / "tables"
    figures = base_dir / "figures"
    logs = base_dir / "logs"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return {"base": base_dir, "tables": tables, "figures": figures, "logs": logs}


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _sheet_name_from_key(key: str, used: set[str]) -> str:
    name = key.replace("chapter5_", "").replace(".csv", "")
    if len(name) > 31:
        name = name[:31]
    base = name
    idx = 1
    while name in used:
        suffix = f"_{idx}"
        name = f"{base[:31 - len(suffix)]}{suffix}"
        idx += 1
    used.add(name)
    return name


def _write_workbook(tables: OrderedDict[str, pd.DataFrame], workbook_path: Path) -> Path:
    used_sheet_names: set[str] = set()
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        for table_name, table_df in tables.items():
            sheet_name = _sheet_name_from_key(table_name, used_sheet_names)
            table_df.to_excel(writer, index=False, sheet_name=sheet_name)
    return workbook_path


def _matrix_for_feature_set(feature_pack: FeaturePack, feature_set: str):
    if feature_set == "A":
        return feature_pack.X_a
    if feature_set == "A+B":
        return feature_pack.X_ab
    if feature_set == "D":
        if feature_pack.X_d is None:
            raise ValueError("Feature set D requested but FeaturePack.X_d is missing.")
        return feature_pack.X_d
    if feature_set == "PACK":
        return feature_pack
    raise ValueError(f"Unsupported feature_set: {feature_set}")


def _positive_scores(estimator: Any, X) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    if hasattr(estimator, "decision_function"):
        score = np.asarray(estimator.decision_function(X))
        if score.ndim > 1:
            score = score[:, 0]
        return score.astype(float)
    return np.asarray(estimator.predict(X), dtype=float)


def _truncate_text(value: Any, limit: int = 180) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\n", " ").replace("\r", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _format_identifier(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        try:
            return str(int(float(text)))
        except Exception:
            return text
    return text


def _exclude_feature_indices(
    feature_names: list[str],
    *,
    exclude_exact: set[str] | None = None,
    exclude_prefixes: tuple[str, ...] = (),
) -> np.ndarray:
    exclude_exact = exclude_exact or set()
    keep_indices: list[int] = []
    for idx, name in enumerate(feature_names):
        if name in exclude_exact:
            continue
        if any(name.startswith(prefix) for prefix in exclude_prefixes):
            continue
        keep_indices.append(idx)
    if not keep_indices:
        raise ValueError("Feature exclusion removed all columns; aborting this ablation variant.")
    return np.asarray(keep_indices, dtype=int)


def _subset_feature_pack_ab(feature_pack: FeaturePack, keep_indices: np.ndarray) -> FeaturePack:
    return FeaturePack(
        X_a=feature_pack.X_a,
        X_ab=feature_pack.X_ab[:, keep_indices],
        X_d=feature_pack.X_d,
        vectorizer=feature_pack.vectorizer,
        text_svd=feature_pack.text_svd,
        extra_feature_names=feature_pack.extra_feature_names,
        feature_names_a=feature_pack.feature_names_a,
        feature_names_ab=[feature_pack.feature_names_ab[i] for i in keep_indices.tolist()],
        feature_names_d=feature_pack.feature_names_d,
    )


def _subset_feature_pack_d(feature_pack: FeaturePack, keep_indices: np.ndarray) -> FeaturePack:
    if feature_pack.X_d is None or feature_pack.feature_names_d is None:
        raise ValueError("Cannot subset D features: feature pack does not include X_d.")
    return FeaturePack(
        X_a=feature_pack.X_a,
        X_ab=feature_pack.X_ab,
        X_d=feature_pack.X_d[:, keep_indices],
        vectorizer=feature_pack.vectorizer,
        text_svd=feature_pack.text_svd,
        extra_feature_names=feature_pack.extra_feature_names,
        feature_names_a=feature_pack.feature_names_a,
        feature_names_ab=feature_pack.feature_names_ab,
        feature_names_d=[feature_pack.feature_names_d[i] for i in keep_indices.tolist()],
    )


def _evaluate_variant(
    variant_name: str,
    trained: TrainedModel,
    test_pack: FeaturePack,
    y_true: pd.Series,
    *,
    base_model: str,
    removed_feature_group: str,
) -> dict[str, Any]:
    X_test = _matrix_for_feature_set(test_pack, trained.feature_set)
    metrics = evaluate_binary_classifier(trained.estimator, X_test, y_true)
    return {
        "model_variant": variant_name,
        "base_model": base_model,
        "removed_feature_group": removed_feature_group,
        "Precision": float(metrics["precision"]),
        "Recall": float(metrics["recall"]),
        "F1": float(metrics["f1"]),
        "ROC-AUC": float(metrics["roc_auc"]),
        "PR-AUC": float(metrics["pr_auc"]),
        "P@Top5%": float(metrics["precision_at_top5pct"]),
        "P@Top10%": float(metrics["precision_at_top10pct"]),
    }


def _build_model_config_summary() -> pd.DataFrame:
    rows = [
        {
            "model_id": "A",
            "algorithm": "LogisticRegression",
            "feature_set": "A",
            "threshold": "0.50",
            "key_params": json.dumps(
                {"solver": "liblinear", "max_iter": 1000, "class_weight": "balanced"},
                ensure_ascii=False,
            ),
            "description": "主线基线：逻辑回归 + 特征集 A",
        },
        {
            "model_id": "B",
            "algorithm": "XGBoost",
            "feature_set": "A",
            "threshold": "0.50",
            "key_params": json.dumps(
                {"n_estimators": 40, "max_depth": 4, "learning_rate": 0.1},
                ensure_ascii=False,
            ),
            "description": "主线基线：XGBoost + 特征集 A",
        },
        {
            "model_id": "C",
            "algorithm": "XGBoost + PredictionThresholdWrapper",
            "feature_set": "A+B",
            "threshold": "0.47",
            "key_params": json.dumps(
                {
                    "n_estimators": 300,
                    "max_depth": 4,
                    "learning_rate": 0.06,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                },
                ensure_ascii=False,
            ),
            "description": "论文主线核心模型：XGBoost + 特征集 A+B",
        },
        {
            "model_id": "D",
            "algorithm": "XGBoost",
            "feature_set": "D",
            "threshold": "0.50",
            "key_params": json.dumps(
                {
                    "n_estimators": 250,
                    "max_depth": 4,
                    "learning_rate": 0.06,
                    "early_stopping_rounds": 35,
                },
                ensure_ascii=False,
            ),
            "description": "扩展模型：XGBoost + 扩展特征集 D",
        },
        {
            "model_id": "E",
            "algorithm": "XGBoost + Hard Negative Mining",
            "feature_set": "A+B",
            "threshold": "0.50",
            "key_params": json.dumps(
                {
                    "n_estimators": 250,
                    "max_depth": 4,
                    "learning_rate": 0.06,
                    "hard_negative_threshold": 0.6,
                    "hard_negative_weight": 1.8,
                },
                ensure_ascii=False,
            ),
            "description": "扩展模型：A+B + 难负样本挖掘",
        },
        {
            "model_id": "F",
            "algorithm": "CatBoost",
            "feature_set": "PACK",
            "threshold": "0.50",
            "key_params": json.dumps(
                {"iterations": 300, "depth": 6, "learning_rate": 0.05, "svd_components": 20},
                ensure_ascii=False,
            ),
            "description": "扩展模型：CatBoost + PACK",
        },
        {
            "model_id": "G",
            "algorithm": "StackingEnsemble",
            "feature_set": "PACK",
            "threshold": "0.50",
            "key_params": json.dumps(
                {"base_models": ["C", "F", "H"], "meta_model": "LogisticRegression"},
                ensure_ascii=False,
            ),
            "description": "扩展模型：Stacking 集成（C/F/H）",
        },
        {
            "model_id": "H",
            "algorithm": "TwoStageClassifier",
            "feature_set": "PACK",
            "threshold": "stage1 adaptive + final 0.50",
            "key_params": json.dumps(
                {
                    "stage1_target_recall": 0.98,
                    "stage1_model": "XGBoost(A+B)",
                    "stage2_model": "XGBoost(D)",
                },
                ensure_ascii=False,
            ),
            "description": "扩展模型：两阶段高召回筛选 + 精排",
        },
    ]
    return pd.DataFrame(rows)


def _build_ablation_tables(
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_pack: FeaturePack,
    test_pack: FeaturePack,
    trained_core_models: dict[str, TrainedModel],
    progress_log_path: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _log("Running strict ablation experiments for C and D", progress_log_path)
    y_train = train_df["is_hot"]
    y_test = test_df["is_hot"]

    rows: list[dict[str, Any]] = []

    rows.append(
        _evaluate_variant(
            "full_model_c",
            trained_core_models["C"],
            test_pack,
            y_test,
            base_model="C",
            removed_feature_group="none",
        )
    )
    rows.append(
        _evaluate_variant(
            "full_model_d",
            trained_core_models["D"],
            test_pack,
            y_test,
            base_model="D",
            removed_feature_group="none",
        )
    )

    c_structure_features = {
        "extra__text_length",
        "extra__question_count",
        "extra__exclaim_count",
        "extra__sentence_count",
        "extra__avg_sentence_length",
        "extra__punctuation_count",
        "extra__punctuation_density",
        "extra__has_link",
        "extra__mention_count",
        "extra__topic_count",
        "extra__digit_count",
        "extra__token_count",
        "extra__type_token_ratio",
    }
    c_time_features = {"meta__dayofweek", "meta__is_am", "meta__is_weekend", "extra__is_holiday"}
    c_domain_features = {"extra__ai_term_count", "extra__positive_hint_count", "extra__negative_hint_count"}

    c_ablation_specs = [
        ("c_without_structure_features", c_structure_features, "structure_features"),
        ("c_without_time_features", c_time_features, "time_features"),
        ("c_without_domain_features", c_domain_features, "domain_features"),
    ]
    for variant_name, removed_features, removed_group in c_ablation_specs:
        keep_idx = _exclude_feature_indices(train_pack.feature_names_ab, exclude_exact=removed_features)
        train_pack_variant = _subset_feature_pack_ab(train_pack, keep_idx)
        test_pack_variant = _subset_feature_pack_ab(test_pack, keep_idx)
        trained_variant = train_model_suite(train_pack_variant, y_train, include=("C",))["C"]
        rows.append(
            _evaluate_variant(
                variant_name,
                trained_variant,
                test_pack_variant,
                y_test,
                base_model="C",
                removed_feature_group=removed_group,
            )
        )

    if train_pack.feature_names_d is None:
        raise ValueError("Feature names for D are missing; build_feature_sets(..., build_d=True) is required.")

    d_ablation_specs = [
        (
            "d_without_sentiment_features",
            set(),
            ("d__sentiment_",),
            "sentiment_features",
        ),
        (
            "d_without_svd_features",
            set(),
            ("svd__", "svd_x_time__"),
            "svd_features",
        ),
        (
            "d_without_time_interactions",
            set(),
            ("d__is_am_x_", "d__is_weekend_x_"),
            "time_interactions",
        ),
        (
            "d_without_sentiment_and_svd",
            set(),
            ("d__sentiment_", "svd__", "svd_x_time__"),
            "sentiment_and_svd",
        ),
    ]
    for variant_name, exact_exclude, prefix_exclude, removed_group in d_ablation_specs:
        keep_idx = _exclude_feature_indices(
            train_pack.feature_names_d,
            exclude_exact=exact_exclude,
            exclude_prefixes=prefix_exclude,
        )
        train_pack_variant = _subset_feature_pack_d(train_pack, keep_idx)
        test_pack_variant = _subset_feature_pack_d(test_pack, keep_idx)
        trained_variant = train_model_suite(train_pack_variant, y_train, include=("D",))["D"]
        rows.append(
            _evaluate_variant(
                variant_name,
                trained_variant,
                test_pack_variant,
                y_test,
                base_model="D",
                removed_feature_group=removed_group,
            )
        )

    ablation_df = pd.DataFrame(rows).sort_values(
        by=["base_model", "model_variant"], ascending=[True, True], kind="stable"
    )

    full_rows = {
        "C": ablation_df.loc[ablation_df["model_variant"] == "full_model_c"].iloc[0],
        "D": ablation_df.loc[ablation_df["model_variant"] == "full_model_d"].iloc[0],
    }
    delta_records: list[dict[str, Any]] = []
    delta_map = {
        "Precision": "delta_precision",
        "Recall": "delta_recall",
        "F1": "delta_f1",
        "ROC-AUC": "delta_roc_auc",
        "PR-AUC": "delta_pr_auc",
        "P@Top5%": "delta_p_top5",
        "P@Top10%": "delta_p_top10",
    }
    for _, row in ablation_df.iterrows():
        base = str(row["base_model"])
        full_row = full_rows[base]
        record: dict[str, Any] = {
            "model_variant": row["model_variant"],
            "base_model": base,
        }
        for metric_col, delta_col in delta_map.items():
            record[delta_col] = float(row[metric_col]) - float(full_row[metric_col])
        delta_records.append(record)

    delta_df = pd.DataFrame(delta_records).sort_values(
        by=["base_model", "model_variant"], ascending=[True, True], kind="stable"
    )
    return ablation_df, delta_df


def _plot_ablation_metric(ablation_df: pd.DataFrame, metric_col: str, output_path: Path, title: str) -> Path:
    chart_df = ablation_df.copy()
    chart_df["sort_key"] = chart_df["base_model"].astype(str) + "_" + chart_df["model_variant"].astype(str)
    chart_df = chart_df.sort_values("sort_key", kind="stable").reset_index(drop=True)
    labels = chart_df["model_variant"].astype(str).tolist()
    values = chart_df[metric_col].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    colors = ["#1f77b4" if label.startswith("full_") else "#6baed6" for label in labels]
    bars = ax.bar(np.arange(len(labels)), values, color=colors)
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.set_ylabel(metric_col)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(0.995, float(value) + 0.015),
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _threshold_sensitivity_table(
    trained_models: dict[str, TrainedModel],
    test_pack: FeaturePack,
    test_df: pd.DataFrame,
    *,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    y_true = np.asarray(test_df["is_hot"], dtype=int)
    rows: list[dict[str, Any]] = []
    for model_id in ("C", "D", "G", "H"):
        trained = trained_models.get(model_id)
        if trained is None:
            continue
        X_test = _matrix_for_feature_set(test_pack, trained.feature_set)
        y_score = _positive_scores(trained.estimator, X_test)
        for threshold in thresholds:
            y_pred = (y_score >= float(threshold)).astype(int)
            rows.append(
                {
                    "model_id": model_id,
                    "threshold": float(threshold),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                }
            )
    return pd.DataFrame(rows).sort_values(["model_id", "threshold"], kind="stable").reset_index(drop=True)


def _plot_threshold_sensitivity(
    threshold_df: pd.DataFrame,
    model_id: str,
    output_path: Path,
    *,
    title: str,
) -> Path:
    subset = threshold_df.loc[threshold_df["model_id"] == model_id].copy()
    if subset.empty:
        raise ValueError(f"No threshold sensitivity data found for model {model_id}.")

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(subset["threshold"], subset["precision"], marker="o", label="Precision", linewidth=1.8)
    ax.plot(subset["threshold"], subset["recall"], marker="s", label="Recall", linewidth=1.8)
    ax.plot(subset["threshold"], subset["f1"], marker="^", label="F1", linewidth=2.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _select_cases_by_type(candidates: pd.DataFrame, n_each: int = 5) -> pd.DataFrame:
    def pick(mask: pd.Series, sort_cols: list[str], ascending: list[bool]) -> pd.DataFrame:
        subset = candidates.loc[mask].sort_values(sort_cols, ascending=ascending, kind="stable").copy()
        if subset.empty:
            raise ValueError("No candidate rows available for one of the required case types.")
        if len(subset) >= n_each:
            return subset.head(n_each).copy()
        repeat_count = n_each - len(subset)
        padded = pd.concat([subset, subset.head(repeat_count)], ignore_index=True)
        return padded.head(n_each).copy()

    groups = [
        (
            "高热度_预测正确",
            (candidates["true_label"] == 1) & (candidates["pred_label"] == 1),
            ["heat_score", "pred_prob"],
            [False, False],
        ),
        (
            "高热度_预测错误",
            (candidates["true_label"] == 1) & (candidates["pred_label"] == 0),
            ["heat_score", "pred_prob"],
            [False, False],
        ),
        (
            "非高热度_预测正确",
            (candidates["true_label"] == 0) & (candidates["pred_label"] == 0),
            ["heat_score", "pred_prob"],
            [True, True],
        ),
        (
            "非高热度_预测错误",
            (candidates["true_label"] == 0) & (candidates["pred_label"] == 1),
            ["pred_prob", "heat_score"],
            [False, True],
        ),
    ]

    parts: list[pd.DataFrame] = []
    case_id = 1
    for case_type, mask, sort_cols, ascending in groups:
        subset = pick(mask, sort_cols, ascending)
        subset["case_type"] = case_type
        subset["case_id"] = [f"case_{idx:02d}" for idx in range(case_id, case_id + len(subset))]
        case_id += len(subset)
        parts.append(subset)
    return pd.concat(parts, ignore_index=True)


def _unwrap_prediction_wrapper(estimator: Any) -> Any:
    current = estimator
    visited: set[int] = set()
    while hasattr(current, "estimator") and current.__class__.__name__ == "PredictionThresholdWrapper":
        ident = id(current)
        if ident in visited:
            break
        visited.add(ident)
        current = current.estimator
    return current


def _top_feature_strings(
    shap_values: np.ndarray,
    feature_names: list[str],
    *,
    top_k: int = 5,
) -> tuple[str, str]:
    positive_idx = np.where(shap_values > 0)[0]
    negative_idx = np.where(shap_values < 0)[0]
    positive_sorted = positive_idx[np.argsort(np.abs(shap_values[positive_idx]))[::-1]]
    negative_sorted = negative_idx[np.argsort(np.abs(shap_values[negative_idx]))[::-1]]

    def fmt(indices: np.ndarray) -> str:
        if len(indices) == 0:
            return ""
        selected = indices[:top_k]
        return "; ".join(f"{feature_names[i]}({shap_values[i]:+.4f})" for i in selected.tolist())

    return fmt(positive_sorted), fmt(negative_sorted)


def _build_local_shap_cases(
    *,
    trained_model_c: TrainedModel,
    test_pack: FeaturePack,
    test_df: pd.DataFrame,
    figure_paths: dict[str, Path],
) -> tuple[pd.DataFrame, list[Path], pd.DataFrame]:
    X_test = test_pack.X_ab
    y_true = np.asarray(test_df["is_hot"], dtype=int)
    y_pred = np.asarray(trained_model_c.estimator.predict(X_test), dtype=int)
    y_prob = _positive_scores(trained_model_c.estimator, X_test)

    candidates = test_df.copy().reset_index(drop=True)
    candidates["_row_id"] = np.arange(len(candidates))
    candidates["true_label"] = y_true
    candidates["pred_label"] = y_pred
    candidates["pred_prob"] = y_prob.astype(float)

    selected = _select_cases_by_type(candidates, n_each=5)
    row_indices = selected["_row_id"].astype(int).to_numpy()

    feature_names = test_pack.feature_names_ab
    model_core = _unwrap_prediction_wrapper(trained_model_c.estimator)
    contribs = np.asarray(
        model_core.get_booster().predict(
            DMatrix(X_test[row_indices]),
            pred_contribs=True,
            validate_features=False,
        ),
        dtype=float,
    )
    shap_values = contribs[:, :-1]
    base_values = contribs[:, -1]

    positive_texts: list[str] = []
    negative_texts: list[str] = []
    for idx in range(len(selected)):
        pos_text, neg_text = _top_feature_strings(shap_values[idx], feature_names)
        positive_texts.append(pos_text)
        negative_texts.append(neg_text)
    selected["top_positive_features"] = positive_texts
    selected["top_negative_features"] = negative_texts

    id_column = "mblogid" if "mblogid" in selected.columns else ("mid" if "mid" in selected.columns else None)
    if id_column is None:
        selected["mid / mblogid"] = ""
    else:
        selected["mid / mblogid"] = selected[id_column].map(_format_identifier)

    selected["publish_time"] = pd.to_datetime(selected.get("publish_time"), errors="coerce").dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    selected["publish_time"] = selected["publish_time"].fillna("")
    selected["content_all"] = selected.get("content_all", "").map(_truncate_text)

    case_table = selected[
        [
            "case_id",
            "case_type",
            "mid / mblogid",
            "publish_time",
            "content_all",
            "true_label",
            "pred_label",
            "pred_prob",
            "heat_score",
            "top_positive_features",
            "top_negative_features",
        ]
    ].copy()

    figure_case_order = []
    for case_type in ["高热度_预测正确", "高热度_预测错误", "非高热度_预测正确", "非高热度_预测错误"]:
        rows = selected.loc[selected["case_type"] == case_type]
        if not rows.empty:
            figure_case_order.append(int(rows.index[0]))
    if len(figure_case_order) < 4:
        for idx in selected.index.tolist():
            if idx not in figure_case_order:
                figure_case_order.append(int(idx))
            if len(figure_case_order) >= 4:
                break

    waterfall_fig_keys = [
        "chapter5_fig_06_shap_waterfall_case_01",
        "chapter5_fig_07_shap_waterfall_case_02",
        "chapter5_fig_08_shap_waterfall_case_03",
        "chapter5_fig_09_shap_waterfall_case_04",
    ]
    created_paths: list[Path] = []
    for fig_key, selected_idx in zip(waterfall_fig_keys, figure_case_order[:4], strict=True):
        output_path = figure_paths[fig_key]
        case_row = selected.loc[selected_idx]
        local_pos = int(np.where(selected.index == selected_idx)[0][0])
        row_id = int(case_row["_row_id"])
        row_values = X_test[row_id]
        dense_values = row_values.toarray().ravel() if sparse.issparse(row_values) else np.asarray(row_values).ravel()
        explanation = shap.Explanation(
            values=shap_values[local_pos],
            base_values=float(base_values[local_pos]),
            data=dense_values,
            feature_names=feature_names,
        )
        plt.figure(figsize=(9.6, 6.4))
        shap.plots.waterfall(explanation, max_display=12, show=False)
        plt.title(f"{case_row['case_id']} | {case_row['case_type']}")
        plt.tight_layout()
        plt.savefig(output_path, dpi=360, bbox_inches="tight")
        plt.close("all")
        created_paths.append(output_path)

    prediction_table = candidates[
        ["_row_id", "true_label", "pred_label", "pred_prob", "heat_score"]
    ].copy()
    return case_table, created_paths, prediction_table


def _feature_tokens_from_field(field_text: str) -> list[str]:
    tokens: list[str] = []
    if not isinstance(field_text, str) or not field_text:
        return tokens
    for part in field_text.split(";"):
        piece = part.strip()
        if not piece:
            continue
        feature = piece.split("(", 1)[0].strip()
        if feature:
            tokens.append(feature)
    return tokens


def _top_k_tokens(series: pd.Series, k: int = 5) -> list[str]:
    counts: dict[str, int] = {}
    for value in series.tolist():
        for token in _feature_tokens_from_field(value):
            counts[token] = counts.get(token, 0) + 1
    return [token for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:k]]


def _build_error_summary(
    prediction_table: pd.DataFrame,
    case_examples: pd.DataFrame,
) -> pd.DataFrame:
    true_label = prediction_table["true_label"].astype(int).to_numpy()
    pred_label = prediction_table["pred_label"].astype(int).to_numpy()

    false_positive_mask = (true_label == 0) & (pred_label == 1)
    false_negative_mask = (true_label == 1) & (pred_label == 0)
    actual_negatives = int((true_label == 0).sum())
    actual_positives = int((true_label == 1).sum())

    false_positive_count = int(false_positive_mask.sum())
    false_negative_count = int(false_negative_mask.sum())
    false_positive_rate = float(false_positive_count / actual_negatives) if actual_negatives else 0.0
    false_negative_rate = float(false_negative_count / actual_positives) if actual_positives else 0.0

    fp_cases = case_examples.loc[case_examples["case_type"] == "非高热度_预测错误"].copy()
    fn_cases = case_examples.loc[case_examples["case_type"] == "高热度_预测错误"].copy()
    error_examples_group_summary = {
        "false_positive_top_positive_features": _top_k_tokens(fp_cases["top_positive_features"], k=5),
        "false_negative_top_negative_features": _top_k_tokens(fn_cases["top_negative_features"], k=5),
        "false_positive_case_ids": fp_cases["case_id"].astype(str).tolist(),
        "false_negative_case_ids": fn_cases["case_id"].astype(str).tolist(),
    }

    return pd.DataFrame(
        [
            {
                "false_positive_count": false_positive_count,
                "false_negative_count": false_negative_count,
                "false_positive_rate": false_positive_rate,
                "false_negative_rate": false_negative_rate,
                "error_examples_group_summary": json.dumps(error_examples_group_summary, ensure_ascii=False),
            }
        ]
    )


def _build_summary_markdown(
    *,
    output_base: Path,
    table_paths: OrderedDict[str, Path],
    figure_paths: OrderedDict[str, Path],
    workbook_path: Path,
    data_csv_path: Path,
    runtime_seconds: float,
) -> Path:
    summary_path = output_base / "chapter5_assets_summary.md"
    lines = [
        "# 第5章补充资产包（自动生成）",
        "",
        "## 数据与口径",
        f"- 数据源：`{data_csv_path}`",
        "- 标签/切分：`weibo_thesis.labeling.build_labels(selection_quantile=0.8, label_quantile=0.8)` + `split_dataset(test_size=0.2, random_state=42)`",
        "- 特征逻辑：`weibo_thesis.features.build_feature_sets(..., build_d=True)`",
        "- 模型逻辑：`weibo_thesis.models.train_model_suite`（仅补充分析，不覆盖主线 A-H 主结果文件）",
        "",
        "## 生成表格",
    ]
    lines.extend([f"- `{path}`" for path in table_paths.values()])
    lines.extend(
        [
            "",
            "## 生成图片",
        ]
    )
    lines.extend([f"- `{path}`" for path in figure_paths.values()])
    lines.extend(
        [
            "",
            "## 写作优先引用文件",
            f"- `{table_paths['chapter5_02_ablation_metrics']}`",
            f"- `{table_paths['chapter5_03_ablation_delta_summary']}`",
            f"- `{table_paths['chapter5_04_local_shap_case_examples']}`",
            f"- `{table_paths['chapter5_05_top_errors_summary']}`",
            f"- `{table_paths['chapter5_06_threshold_sensitivity']}`",
            f"- `{workbook_path}`",
            "",
            f"- 脚本运行耗时：{runtime_seconds:.2f} 秒",
        ]
    )
    summary_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return summary_path


def build_chapter5_assets() -> dict[str, Any]:
    started = time.time()
    root = Path(__file__).resolve().parents[2]
    cleaned_csv_path = root / "数据" / "清洗后数据" / "weibo_ai_cleaned.csv"
    if not cleaned_csv_path.exists():
        raise FileNotFoundError(f"Expected cleaned dataset was not found: {cleaned_csv_path}")

    output_layout = _ensure_dirs(root / "output" / "chapter5_assets")
    tables_dir = output_layout["tables"]
    figures_dir = output_layout["figures"]
    logs_dir = output_layout["logs"]
    progress_log_path = logs_dir / "build_chapter5_assets_progress.log"
    progress_log_path.write_text("", encoding="utf-8")

    _log("Loading cleaned dataset and rebuilding labels/splits", progress_log_path)
    raw_df = load_raw_weibo_csv(cleaned_csv_path)
    labeled_df, weights, threshold = build_labels(raw_df, selection_quantile=0.8, label_quantile=0.8)
    train_df, test_df = split_dataset(labeled_df, target_column="is_hot", test_size=0.2, random_state=42)
    _log(
        f"Dataset rows: total={len(labeled_df)}, train={len(train_df)}, test={len(test_df)}, label_threshold={threshold:.6f}",
        progress_log_path,
    )

    _log("Building feature packs (A/A+B/D/PACK) for train and test", progress_log_path)
    feature_cache_dir = output_layout["base"] / "cache" / "features"
    train_pack = build_feature_sets(
        train_df,
        fit=True,
        build_d=True,
        cache_dir=feature_cache_dir,
        cache_key="chapter5_train",
    )
    test_pack = build_feature_sets(
        test_df,
        fit=False,
        vectorizer=train_pack.vectorizer,
        text_svd=train_pack.text_svd,
        build_d=True,
        cache_dir=feature_cache_dir,
        cache_key="chapter5_test",
    )

    _log("Training core models required for chapter-5 supplements: C/D/F/G/H", progress_log_path)
    trained_core_models = train_model_suite(train_pack, train_df["is_hot"], include=("C", "D", "F", "H", "G"))

    _log("Generating model configuration summary table", progress_log_path)
    model_config_df = _build_model_config_summary()

    ablation_df, ablation_delta_df = _build_ablation_tables(
        train_df=train_df,
        test_df=test_df,
        train_pack=train_pack,
        test_pack=test_pack,
        trained_core_models=trained_core_models,
        progress_log_path=progress_log_path,
    )

    _log("Rendering ablation comparison figures", progress_log_path)
    figure_paths: OrderedDict[str, Path] = OrderedDict(
        (key, figures_dir / filename) for key, filename in FIGURE_FILES.items()
    )
    _plot_ablation_metric(
        ablation_df,
        metric_col="F1",
        output_path=figure_paths["chapter5_fig_01_ablation_f1"],
        title="Ablation Comparison: F1",
    )
    _plot_ablation_metric(
        ablation_df,
        metric_col="ROC-AUC",
        output_path=figure_paths["chapter5_fig_02_ablation_roc_auc"],
        title="Ablation Comparison: ROC-AUC",
    )
    _plot_ablation_metric(
        ablation_df,
        metric_col="PR-AUC",
        output_path=figure_paths["chapter5_fig_03_ablation_pr_auc"],
        title="Ablation Comparison: PR-AUC",
    )

    _log("Computing threshold sensitivity (C/D/G/H)", progress_log_path)
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    threshold_df = _threshold_sensitivity_table(
        trained_models=trained_core_models,
        test_pack=test_pack,
        test_df=test_df,
        thresholds=thresholds,
    )
    _plot_threshold_sensitivity(
        threshold_df,
        "C",
        figure_paths["chapter5_fig_04_threshold_sensitivity_model_c"],
        title="Threshold Sensitivity - Model C",
    )
    _plot_threshold_sensitivity(
        threshold_df,
        "D",
        figure_paths["chapter5_fig_05_threshold_sensitivity_model_d"],
        title="Threshold Sensitivity - Model D",
    )

    _log("Building local SHAP case table and waterfall figures around model C", progress_log_path)
    local_case_df, waterfall_paths, prediction_table = _build_local_shap_cases(
        trained_model_c=trained_core_models["C"],
        test_pack=test_pack,
        test_df=test_df,
        figure_paths=figure_paths,
    )
    for path in waterfall_paths:
        _log(f"Generated SHAP waterfall figure: {path}", progress_log_path)

    _log("Summarizing false-positive / false-negative errors", progress_log_path)
    top_error_df = _build_error_summary(prediction_table, local_case_df)

    tables: OrderedDict[str, pd.DataFrame] = OrderedDict(
        [
            ("chapter5_01_model_config_summary", model_config_df),
            ("chapter5_02_ablation_metrics", ablation_df),
            ("chapter5_03_ablation_delta_summary", ablation_delta_df),
            ("chapter5_04_local_shap_case_examples", local_case_df),
            ("chapter5_05_top_errors_summary", top_error_df),
            ("chapter5_06_threshold_sensitivity", threshold_df),
        ]
    )

    table_paths: OrderedDict[str, Path] = OrderedDict()
    for key, filename in TABLE_FILES.items():
        table_paths[key] = _write_csv(tables[key], tables_dir / filename)

    workbook_path = _write_workbook(tables, output_layout["base"] / "chapter5_tables.xlsx")
    runtime_seconds = time.time() - started
    summary_md_path = _build_summary_markdown(
        output_base=output_layout["base"],
        table_paths=table_paths,
        figure_paths=figure_paths,
        workbook_path=workbook_path,
        data_csv_path=cleaned_csv_path,
        runtime_seconds=runtime_seconds,
    )

    log_payload = {
        "runtime_seconds": round(runtime_seconds, 3),
        "input": {
            "cleaned_csv": str(cleaned_csv_path),
            "rows_total": int(len(labeled_df)),
            "rows_train": int(len(train_df)),
            "rows_test": int(len(test_df)),
            "label_threshold": float(threshold),
            "entropy_weights": {k: float(v) for k, v in weights.items()},
        },
        "outputs": {
            "tables": {key: str(path) for key, path in table_paths.items()},
            "figures": {key: str(path) for key, path in figure_paths.items()},
            "workbook": str(workbook_path),
            "summary_md": str(summary_md_path),
        },
    }
    run_log_path = logs_dir / "build_chapter5_assets_log.json"
    run_log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Chapter 5 assets build completed ===")
    print("Generated tables:")
    for path in table_paths.values():
        print(f"- {path}")
    print("Generated figures:")
    for path in figure_paths.values():
        print(f"- {path}")
    print("Best files for chapter writing:")
    print(f"- {summary_md_path}")
    print(f"- {workbook_path}")
    print(f"- {table_paths['chapter5_02_ablation_metrics']}")
    print(f"- {table_paths['chapter5_03_ablation_delta_summary']}")
    print(f"- {table_paths['chapter5_04_local_shap_case_examples']}")
    print(f"- {table_paths['chapter5_05_top_errors_summary']}")
    print(f"- {table_paths['chapter5_06_threshold_sensitivity']}")

    return {
        "table_paths": table_paths,
        "figure_paths": figure_paths,
        "workbook_path": workbook_path,
        "summary_md_path": summary_md_path,
        "log_path": run_log_path,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Chapter 5 supplementary analysis assets.")
    return parser


def main() -> None:
    _build_arg_parser().parse_args()
    build_chapter5_assets()


if __name__ == "__main__":
    main()

