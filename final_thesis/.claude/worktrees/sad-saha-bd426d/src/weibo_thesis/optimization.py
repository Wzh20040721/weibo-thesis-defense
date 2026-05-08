from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    params: dict[str, Any]


@dataclass(frozen=True)
class ThresholdSearchResult:
    threshold: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    business_score: float


@dataclass(frozen=True)
class CandidateEvaluation:
    name: str
    params: dict[str, Any]
    best_iteration: int
    validation_threshold: ThresholdSearchResult
    validation_default_threshold: ThresholdSearchResult


def compute_scale_pos_weight(y: Sequence[int], multiplier: float = 1.0) -> float:
    labels = np.asarray(y)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives <= 0 or negatives <= 0:
        return 1.0
    return float(negatives / positives * multiplier)


def adjust_scale_pos_weight(
    *,
    candidate_scale_pos_weight: float,
    reference_scale_pos_weight: float,
    target_scale_pos_weight: float,
) -> float:
    if reference_scale_pos_weight <= 0:
        return float(target_scale_pos_weight)
    multiplier = float(candidate_scale_pos_weight) / float(reference_scale_pos_weight)
    return float(target_scale_pos_weight) * multiplier


def build_candidate_specs(base_scale_pos_weight: float) -> list[CandidateSpec]:
    def spec(name: str, **params: Any) -> CandidateSpec:
        return CandidateSpec(name=name, params=params)

    return [
        spec(
            "baseline_current",
            n_estimators=300,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            max_delta_step=0,
            scale_pos_weight=base_scale_pos_weight,
        ),
        spec(
            "recall_focused",
            n_estimators=360,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=2,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.5,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 1.20,
        ),
        spec(
            "regularized",
            n_estimators=340,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.10,
            reg_alpha=0.10,
            reg_lambda=2.0,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 0.90,
        ),
        spec(
            "precision_guard",
            n_estimators=340,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.75,
            colsample_bytree=0.8,
            min_child_weight=4,
            gamma=0.05,
            reg_alpha=0.08,
            reg_lambda=2.5,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 0.85,
        ),
        spec(
            "high_recall_aggressive",
            n_estimators=480,
            max_depth=6,
            learning_rate=0.035,
            subsample=0.9,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 1.35,
        ),
        spec(
            "balanced_deep",
            n_estimators=420,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            gamma=0.05,
            reg_alpha=0.02,
            reg_lambda=1.8,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 1.10,
        ),
        spec(
            "conservative_precision",
            n_estimators=400,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.7,
            colsample_bytree=0.75,
            min_child_weight=6,
            gamma=0.10,
            reg_alpha=0.12,
            reg_lambda=2.8,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 0.75,
        ),
        spec(
            "compact_regularized",
            n_estimators=360,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=8,
            gamma=0.15,
            reg_alpha=0.15,
            reg_lambda=3.0,
            max_delta_step=1,
            scale_pos_weight=base_scale_pos_weight * 0.95,
        ),
    ]


def build_screening_candidate_specs(
    candidates: Sequence[CandidateSpec],
    *,
    n_estimators_cap: int,
) -> list[CandidateSpec]:
    capped_estimators = max(int(n_estimators_cap), 1)
    screening_specs: list[CandidateSpec] = []
    for candidate in candidates:
        params = dict(candidate.params)
        params["n_estimators"] = min(int(params.get("n_estimators", capped_estimators)), capped_estimators)
        screening_specs.append(CandidateSpec(name=candidate.name, params=params))
    return screening_specs


def _candidate_ranking_key(candidate: CandidateEvaluation) -> tuple[float, float, float, float, float]:
    metrics = candidate.validation_threshold
    return (
        float(metrics.business_score),
        float(metrics.f1),
        float(metrics.roc_auc),
        float(metrics.precision),
        float(metrics.recall),
    )


def rank_candidate_evaluations(candidates: Sequence[CandidateEvaluation]) -> list[CandidateEvaluation]:
    return sorted(candidates, key=_candidate_ranking_key, reverse=True)


def select_stage_two_candidates(
    candidates: Sequence[CandidateEvaluation],
    *,
    finalist_count: int = 2,
    incumbent_name: str = "baseline_current",
) -> list[CandidateEvaluation]:
    ranked = rank_candidate_evaluations(candidates)
    incumbent = next((candidate for candidate in ranked if candidate.name == incumbent_name), None)
    if incumbent is None:
        raise ValueError(f"incumbent candidate '{incumbent_name}' not found")

    finalists: list[CandidateEvaluation] = []
    seen_names: set[str] = set()

    for candidate in ranked[: max(finalist_count, 0)]:
        if candidate.name in seen_names:
            continue
        finalists.append(candidate)
        seen_names.add(candidate.name)

    if incumbent.name not in seen_names:
        finalists.append(incumbent)

    return finalists


def stratified_subsample_indices(
    labels: Sequence[int],
    *,
    fraction: float,
    minimum_rows: int = 1,
    random_state: int = 42,
) -> np.ndarray:
    labels_array = np.asarray(labels)
    total_rows = int(labels_array.shape[0])
    if total_rows <= 0:
        return np.asarray([], dtype=int)

    requested_rows = max(int(round(total_rows * float(fraction))), int(minimum_rows))
    requested_rows = min(total_rows, max(requested_rows, 1))
    if requested_rows >= total_rows or fraction >= 1.0:
        return np.arange(total_rows, dtype=int)

    indices = np.arange(total_rows, dtype=int)
    stratify = None
    unique_labels, label_counts = np.unique(labels_array, return_counts=True)
    if len(unique_labels) >= 2 and int(label_counts.min()) >= 2 and requested_rows >= len(unique_labels):
        stratify = labels_array

    sampled_indices, _ = train_test_split(
        indices,
        train_size=requested_rows,
        random_state=random_state,
        stratify=stratify,
    )
    return np.sort(np.asarray(sampled_indices, dtype=int))


def _business_score(precision: float, recall: float, f1: float, roc_auc: float) -> float:
    return float(0.30 * precision + 0.30 * recall + 0.25 * f1 + 0.15 * roc_auc)


def _binary_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_score: Sequence[float]) -> ThresholdSearchResult:
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    y_score_array = np.asarray(y_score)

    precision = float(precision_score(y_true_array, y_pred_array, zero_division=0))
    recall = float(recall_score(y_true_array, y_pred_array, zero_division=0))
    f1 = float(f1_score(y_true_array, y_pred_array, zero_division=0))
    roc_auc = float("nan")
    if len(np.unique(y_true_array)) >= 2:
        try:
            roc_auc = float(roc_auc_score(y_true_array, y_score_array))
        except ValueError:
            roc_auc = float("nan")

    return ThresholdSearchResult(
        threshold=0.5,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        business_score=_business_score(precision, recall, f1, roc_auc if np.isfinite(roc_auc) else 0.0),
    )


def metrics_at_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    threshold: float,
) -> ThresholdSearchResult:
    metrics = _binary_metrics(
        y_true=np.asarray(y_true),
        y_pred=(np.asarray(y_score) >= float(threshold)).astype(int),
        y_score=np.asarray(y_score),
    )
    return ThresholdSearchResult(
        threshold=float(threshold),
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
        roc_auc=metrics.roc_auc,
        business_score=metrics.business_score,
    )


def search_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    thresholds: Iterable[float] | None = None,
    min_precision: float = 0.30,
    min_recall: float = 0.55,
) -> tuple[ThresholdSearchResult, pd.DataFrame]:
    y_true_array = np.asarray(y_true)
    y_score_array = np.asarray(y_score)

    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 91), 4)

    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        metrics = metrics_at_threshold(y_true_array, y_score_array, threshold=float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "roc_auc": metrics.roc_auc,
                "business_score": metrics.business_score,
            }
        )

    frame = pd.DataFrame(rows)
    qualified = frame[(frame["precision"] >= min_precision) & (frame["recall"] >= min_recall)]
    search_pool = qualified if not qualified.empty else frame

    best = search_pool.sort_values(
        ["business_score", "f1", "roc_auc", "precision", "recall"],
        ascending=[False, False, False, False, False],
        kind="stable",
    ).iloc[0]
    result = ThresholdSearchResult(
        threshold=float(best["threshold"]),
        precision=float(best["precision"]),
        recall=float(best["recall"]),
        f1=float(best["f1"]),
        roc_auc=float(best["roc_auc"]),
        business_score=float(best["business_score"]),
    )
    return result, frame


def make_xgb_classifier(params: dict[str, Any]) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=8,
        **params,
    )


@dataclass(frozen=True)
class PredictionThresholdWrapper:
    estimator: Any
    threshold: float

    def predict_proba(self, X: Any, **kwargs):
        return self.estimator.predict_proba(X, **kwargs)

    def predict(self, X: Any, **kwargs):
        proba = self.predict_proba(X, **kwargs)
        positive = np.asarray(proba)[:, 1]
        return (positive >= self.threshold).astype(int)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (CandidateSpec, ThresholdSearchResult, CandidateEvaluation)):
        return asdict(obj)
    if isinstance(obj, list):
        return [to_jsonable(item) for item in obj]
    if isinstance(obj, dict):
        return {key: to_jsonable(value) for key, value in obj.items()}
    return obj


__all__ = [
    "adjust_scale_pos_weight",
    "CandidateEvaluation",
    "CandidateSpec",
    "PredictionThresholdWrapper",
    "ThresholdSearchResult",
    "build_candidate_specs",
    "build_screening_candidate_specs",
    "compute_scale_pos_weight",
    "make_xgb_classifier",
    "metrics_at_threshold",
    "rank_candidate_evaluations",
    "search_threshold",
    "select_stage_two_candidates",
    "stratified_subsample_indices",
    "to_jsonable",
]
