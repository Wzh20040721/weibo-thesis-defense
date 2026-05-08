from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.model_selection import train_test_split

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.features import build_feature_sets
from weibo_thesis.labeling import build_labels, split_dataset
from weibo_thesis.optimization import (
    CandidateEvaluation,
    adjust_scale_pos_weight,
    build_candidate_specs,
    build_screening_candidate_specs,
    compute_scale_pos_weight,
    make_xgb_classifier,
    metrics_at_threshold,
    rank_candidate_evaluations,
    search_threshold,
    select_stage_two_candidates,
    stratified_subsample_indices,
    to_jsonable,
)
from weibo_thesis.paths import project_paths

STAGE_ONE_TRAIN_FRACTION = 0.25
STAGE_ONE_VAL_FRACTION = 0.40
STAGE_ONE_MIN_TRAIN_ROWS = 8000
STAGE_ONE_MIN_VAL_ROWS = 2500
STAGE_ONE_N_ESTIMATORS_CAP = 180
STAGE_ONE_EARLY_STOPPING_ROUNDS = 20
STAGE_ONE_THRESHOLD_GRID = np.round(np.linspace(0.10, 0.90, 17), 4)
STAGE_TWO_FINALIST_COUNT = 1
INCUMBENT_CANDIDATE_NAME = "baseline_current"


def _progress(message: str) -> None:
    print(f"[model-c-optimization] {message}", file=sys.stderr, flush=True)


def _candidate_report_item(candidate: CandidateEvaluation) -> dict[str, object]:
    return {
        "name": candidate.name,
        "params": candidate.params,
        "best_iteration": candidate.best_iteration,
        "validation_threshold": to_jsonable(candidate.validation_threshold),
        "validation_default_threshold": to_jsonable(candidate.validation_default_threshold),
    }


def _run_candidate_stage(
    *,
    stage_name: str,
    candidates: list[tuple[str, dict[str, float]]],
    X_train,
    y_train,
    X_val,
    y_val,
    early_stopping_rounds: int = 30,
    thresholds: list[float] | np.ndarray | None = None,
) -> list[CandidateEvaluation]:
    results: list[CandidateEvaluation] = []
    total = len(candidates)
    for index, (candidate_name, params) in enumerate(candidates, start=1):
        _progress(f"{stage_name}: {index}/{total} candidate={candidate_name}")
        results.append(
            _fit_candidate(
                X_train,
                y_train,
                X_val,
                y_val,
                candidate_name,
                params,
                early_stopping_rounds=early_stopping_rounds,
                thresholds=thresholds,
            )
        )
    return rank_candidate_evaluations(results)


def _fit_candidate(
    X_train,
    y_train,
    X_val,
    y_val,
    spec_name: str,
    params: dict[str, float],
    *,
    early_stopping_rounds: int = 30,
    thresholds: list[float] | np.ndarray | None = None,
) -> CandidateEvaluation:
    model = make_xgb_classifier(params)
    fit_kwargs = {
        "eval_set": [(X_val, y_val)],
        "verbose": False,
    }
    try:
        model.fit(X_train, y_train, early_stopping_rounds=early_stopping_rounds, **fit_kwargs)
    except TypeError:
        model.set_params(early_stopping_rounds=early_stopping_rounds)
        model.fit(X_train, y_train, **fit_kwargs)

    best_iteration = int(getattr(model, "best_iteration", params["n_estimators"] - 1) or (params["n_estimators"] - 1))
    y_val_score = np.asarray(model.predict_proba(X_val))[:, 1]
    threshold_result, _ = search_threshold(y_val, y_val_score, thresholds=thresholds)
    default_result = metrics_at_threshold(y_val, y_val_score, threshold=0.5)
    return CandidateEvaluation(
        name=spec_name,
        params=params,
        best_iteration=best_iteration + 1,
        validation_threshold=threshold_result,
        validation_default_threshold=default_result,
    )


def _refit_best_candidate(
    candidate: CandidateEvaluation,
    X_train,
    y_train,
    X_test,
    y_test,
    reference_scale_pos_weight: float,
    full_scale_pos_weight: float,
) -> dict[str, object]:
    params = dict(candidate.params)
    params["scale_pos_weight"] = adjust_scale_pos_weight(
        candidate_scale_pos_weight=float(candidate.params["scale_pos_weight"]),
        reference_scale_pos_weight=reference_scale_pos_weight,
        target_scale_pos_weight=full_scale_pos_weight,
    )
    params["n_estimators"] = candidate.best_iteration
    model = make_xgb_classifier(params)
    model.fit(X_train, y_train, verbose=False)

    y_test_score = np.asarray(model.predict_proba(X_test))[:, 1]
    threshold = candidate.validation_threshold.threshold
    test_metrics = to_jsonable(metrics_at_threshold(y_test, y_test_score, threshold=threshold))
    default_metrics = to_jsonable(metrics_at_threshold(y_test, y_test_score, threshold=0.5))
    return {
        "refit_params": params,
        "threshold": threshold,
        "test_metrics": test_metrics,
        "test_default_metrics": default_metrics,
    }


def main() -> dict[str, object]:
    paths = project_paths()
    feature_cache_dir = getattr(paths, "feature_cache_dir", None)
    _progress("loading raw data and labels")
    raw_df = load_raw_weibo_csv(paths.raw_csv)
    labeled_df, _, _ = build_labels(
        raw_df,
        selection_quantile=0.8,
        label_quantile=0.8,
    )
    train_df, test_df = split_dataset(labeled_df, target_column="is_hot", test_size=0.2, random_state=42)
    train_inner_df, val_df = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=train_df["is_hot"],
    )
    base_scale_pos_weight = compute_scale_pos_weight(train_inner_df["is_hot"])
    candidate_specs = build_candidate_specs(base_scale_pos_weight)
    candidate_lookup = {spec.name: spec for spec in candidate_specs}
    stage_one_specs = build_screening_candidate_specs(
        candidate_specs,
        n_estimators_cap=STAGE_ONE_N_ESTIMATORS_CAP,
    )

    train_inner_labels = np.asarray(train_inner_df["is_hot"])
    val_labels = np.asarray(val_df["is_hot"])
    stage_one_train_indices = stratified_subsample_indices(
        train_inner_labels,
        fraction=STAGE_ONE_TRAIN_FRACTION,
        minimum_rows=STAGE_ONE_MIN_TRAIN_ROWS,
        random_state=42,
    )
    stage_one_val_indices = stratified_subsample_indices(
        val_labels,
        fraction=STAGE_ONE_VAL_FRACTION,
        minimum_rows=STAGE_ONE_MIN_VAL_ROWS,
        random_state=42,
    )
    stage_one_train_df = train_inner_df.iloc[stage_one_train_indices].copy()
    stage_one_val_df = val_df.iloc[stage_one_val_indices].copy()
    stage_one_train_labels = np.asarray(stage_one_train_df["is_hot"])
    stage_one_val_labels = np.asarray(stage_one_val_df["is_hot"])

    _progress(
        "stage_one screening "
        f"train_rows={len(stage_one_train_indices)}/{len(train_inner_labels)} "
        f"val_rows={len(stage_one_val_indices)}/{len(val_labels)} "
        f"candidates={len(candidate_specs)} "
        f"n_estimators_cap={STAGE_ONE_N_ESTIMATORS_CAP}"
    )
    _progress("stage_one feature build")
    stage_one_train_kwargs: dict[str, object] = {}
    if feature_cache_dir is not None:
        stage_one_train_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "model_c_stage_one_train",
        }
    stage_one_train_pack = build_feature_sets(stage_one_train_df, fit=True, **stage_one_train_kwargs)
    stage_one_val_kwargs: dict[str, object] = {}
    if feature_cache_dir is not None:
        stage_one_val_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "model_c_stage_one_val",
        }
    stage_one_val_pack = build_feature_sets(
        stage_one_val_df,
        fit=False,
        vectorizer=stage_one_train_pack.vectorizer,
        **stage_one_val_kwargs,
    )
    stage_one_results = _run_candidate_stage(
        stage_name="stage_one/subsample_screening",
        candidates=[(spec.name, spec.params) for spec in stage_one_specs],
        X_train=stage_one_train_pack.X_ab,
        y_train=stage_one_train_labels,
        X_val=stage_one_val_pack.X_ab,
        y_val=stage_one_val_labels,
        early_stopping_rounds=STAGE_ONE_EARLY_STOPPING_ROUNDS,
        thresholds=STAGE_ONE_THRESHOLD_GRID,
    )
    stage_one_result_items = [_candidate_report_item(item) for item in stage_one_results]
    stage_one_candidate_count = len(stage_one_results)
    stage_two_finalists = select_stage_two_candidates(
        stage_one_results,
        finalist_count=STAGE_TWO_FINALIST_COUNT,
        incumbent_name=INCUMBENT_CANDIDATE_NAME,
    )
    _progress(
        "stage_two finalists="
        + ", ".join(candidate.name for candidate in stage_two_finalists)
    )
    del stage_one_train_pack, stage_one_val_pack, stage_one_train_df, stage_one_val_df
    gc.collect()

    _progress("stage_two feature build")
    stage_two_train_kwargs: dict[str, object] = {}
    if feature_cache_dir is not None:
        stage_two_train_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "model_c_stage_two_train",
        }
    train_pack = build_feature_sets(train_inner_df, fit=True, **stage_two_train_kwargs)
    stage_two_val_kwargs: dict[str, object] = {}
    if feature_cache_dir is not None:
        stage_two_val_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "model_c_stage_two_val",
        }
    val_pack = build_feature_sets(
        val_df,
        fit=False,
        vectorizer=train_pack.vectorizer,
        **stage_two_val_kwargs,
    )
    stage_two_results = _run_candidate_stage(
        stage_name="stage_two/full_validation",
        candidates=[
            (candidate.name, dict(candidate_lookup[candidate.name].params))
            for candidate in stage_two_finalists
        ],
        X_train=train_pack.X_ab,
        y_train=train_inner_labels,
        X_val=val_pack.X_ab,
        y_val=val_labels,
    )
    best_candidate = stage_two_results[0]

    del stage_one_results, train_pack, val_pack
    gc.collect()

    _progress("final_refit feature build")
    final_train_kwargs: dict[str, object] = {}
    if feature_cache_dir is not None:
        final_train_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "model_c_final_refit_train",
        }
    full_train_pack = build_feature_sets(train_df, fit=True, **final_train_kwargs)
    final_test_kwargs: dict[str, object] = {}
    if feature_cache_dir is not None:
        final_test_kwargs = {
            "cache_dir": feature_cache_dir,
            "cache_key": "model_c_final_refit_test",
        }
    test_pack = build_feature_sets(
        test_df,
        fit=False,
        vectorizer=full_train_pack.vectorizer,
        **final_test_kwargs,
    )
    full_scale_pos_weight = compute_scale_pos_weight(train_df["is_hot"])
    _progress(f"final_refit candidate={best_candidate.name}")
    final_metrics = _refit_best_candidate(
        best_candidate,
        full_train_pack.X_ab,
        train_df["is_hot"],
        test_pack.X_ab,
        test_df["is_hot"],
        base_scale_pos_weight,
        full_scale_pos_weight,
    )

    report = {
        "candidate_count": len(stage_two_results),
        "screened_candidate_count": stage_one_candidate_count,
        "candidates": [_candidate_report_item(item) for item in stage_two_results],
        "best_candidate": {
            "name": best_candidate.name,
            "params": best_candidate.params,
            "best_iteration": best_candidate.best_iteration,
            "validation_threshold": to_jsonable(best_candidate.validation_threshold),
            "validation_default_threshold": to_jsonable(best_candidate.validation_default_threshold),
            "test_result": final_metrics,
        },
        "stages": {
            "stage_one": {
                "name": "subsample_screening",
                "candidate_count": stage_one_candidate_count,
                "train_rows": int(len(stage_one_train_indices)),
                "validation_rows": int(len(stage_one_val_indices)),
                "train_fraction": STAGE_ONE_TRAIN_FRACTION,
                "validation_fraction": STAGE_ONE_VAL_FRACTION,
                "n_estimators_cap": STAGE_ONE_N_ESTIMATORS_CAP,
                "incumbent_name": INCUMBENT_CANDIDATE_NAME,
                "advanced_candidates": [candidate.name for candidate in stage_two_finalists],
                "results": stage_one_result_items,
            },
            "stage_two": {
                "name": "full_validation",
                "candidate_count": len(stage_two_results),
                "incumbent_name": INCUMBENT_CANDIDATE_NAME,
                "results": [_candidate_report_item(item) for item in stage_two_results],
            },
            "final_refit": {
                "name": "full_train_refit",
                "candidate_name": best_candidate.name,
            },
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
