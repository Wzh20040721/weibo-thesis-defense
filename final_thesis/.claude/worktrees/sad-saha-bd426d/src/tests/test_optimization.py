import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from weibo_thesis.optimization import (
    build_screening_candidate_specs,
    CandidateEvaluation,
    CandidateSpec,
    ThresholdSearchResult,
    adjust_scale_pos_weight,
    build_candidate_specs,
    compute_scale_pos_weight,
    metrics_at_threshold,
    search_threshold,
    select_stage_two_candidates,
    stratified_subsample_indices,
)


def test_compute_scale_pos_weight_uses_negative_to_positive_ratio():
    weight = compute_scale_pos_weight([0, 0, 0, 1])

    assert weight == 3.0


def test_build_candidate_specs_returns_multiple_distinct_xgb_configs():
    specs = build_candidate_specs(4.0)

    assert len(specs) >= 6
    assert len({spec.name for spec in specs}) == len(specs)
    assert all("scale_pos_weight" in spec.params for spec in specs)
    assert specs[0].params["scale_pos_weight"] == 4.0


def test_build_candidate_specs_spans_broader_imbalance_and_capacity_choices():
    base_weight = 4.0
    specs = build_candidate_specs(base_weight)
    weights = [spec.params["scale_pos_weight"] for spec in specs]
    depths = [spec.params["max_depth"] for spec in specs]

    assert any(weight >= base_weight * 1.30 for weight in weights)
    assert any(weight <= base_weight * 0.75 for weight in weights)
    assert any(depth <= 3 for depth in depths)
    assert any(depth >= 6 for depth in depths)


def test_build_screening_candidate_specs_caps_estimators_without_mutating_original_specs():
    specs = build_candidate_specs(4.0)

    screening_specs = build_screening_candidate_specs(specs, n_estimators_cap=180)

    assert len(screening_specs) == len(specs)
    assert [spec.name for spec in screening_specs] == [spec.name for spec in specs]
    assert all(spec.params["n_estimators"] <= 180 for spec in screening_specs)
    assert screening_specs[0].params["scale_pos_weight"] == specs[0].params["scale_pos_weight"]
    assert specs[0].params["n_estimators"] == 300


def test_search_threshold_prefers_qualified_threshold_when_available():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.10, 0.15, 0.20, 0.80, 0.85, 0.90])

    result, frame = search_threshold(
        y_true,
        y_score,
        thresholds=[0.2, 0.5, 0.7],
        min_precision=0.5,
        min_recall=0.5,
    )

    assert result.threshold in {0.5, 0.7}
    assert result.precision >= 0.5
    assert result.recall >= 0.5
    assert "business_score" in frame.columns


def test_adjust_scale_pos_weight_preserves_candidate_multiplier():
    adjusted = adjust_scale_pos_weight(
        candidate_scale_pos_weight=4.8,
        reference_scale_pos_weight=4.0,
        target_scale_pos_weight=5.0,
    )

    assert adjusted == 6.0


def test_metrics_at_threshold_matches_expected_binary_metrics():
    result = metrics_at_threshold(
        y_true=np.array([0, 0, 1, 1]),
        y_score=np.array([0.10, 0.60, 0.70, 0.90]),
        threshold=0.50,
    )

    assert result.threshold == 0.50
    assert result.precision == 2 / 3
    assert result.recall == 1.0
    assert result.f1 == 0.8
    assert result.roc_auc == 1.0


def _candidate_result(name: str, business_score: float) -> CandidateEvaluation:
    threshold_result = ThresholdSearchResult(
        threshold=0.42,
        precision=0.31,
        recall=0.61,
        f1=0.41,
        roc_auc=0.71,
        business_score=business_score,
    )
    return CandidateEvaluation(
        name=name,
        params={"scale_pos_weight": 4.0, "n_estimators": 300, "max_depth": 4},
        best_iteration=123,
        validation_threshold=threshold_result,
        validation_default_threshold=threshold_result,
    )


def test_select_stage_two_candidates_keeps_top_ranked_plus_incumbent():
    stage_one_results = [
        _candidate_result("challenger_best", 0.91),
        _candidate_result("challenger_second", 0.88),
        _candidate_result("challenger_third", 0.80),
        _candidate_result("baseline_current", 0.62),
    ]

    selected = select_stage_two_candidates(
        stage_one_results,
        finalist_count=2,
        incumbent_name="baseline_current",
    )

    assert [candidate.name for candidate in selected] == [
        "challenger_best",
        "challenger_second",
        "baseline_current",
    ]


def test_select_stage_two_candidates_does_not_duplicate_incumbent():
    stage_one_results = [
        _candidate_result("baseline_current", 0.93),
        _candidate_result("challenger_second", 0.87),
        _candidate_result("challenger_third", 0.79),
    ]

    selected = select_stage_two_candidates(
        stage_one_results,
        finalist_count=2,
        incumbent_name="baseline_current",
    )

    assert [candidate.name for candidate in selected] == [
        "baseline_current",
        "challenger_second",
    ]


def test_select_stage_two_candidates_with_single_finalist_still_keeps_incumbent():
    stage_one_results = [
        _candidate_result("challenger_best", 0.91),
        _candidate_result("challenger_second", 0.88),
        _candidate_result("baseline_current", 0.62),
    ]

    selected = select_stage_two_candidates(
        stage_one_results,
        finalist_count=1,
        incumbent_name="baseline_current",
    )

    assert [candidate.name for candidate in selected] == [
        "challenger_best",
        "baseline_current",
    ]


def test_stratified_subsample_indices_returns_balanced_subset_when_downsampling():
    labels = np.array([0] * 80 + [1] * 20)

    indices = stratified_subsample_indices(
        labels,
        fraction=0.25,
        minimum_rows=10,
        random_state=42,
    )

    sampled_labels = labels[indices]

    assert len(indices) == 25
    assert sampled_labels.sum() == 5
    assert len(np.unique(sampled_labels)) == 2


def _load_run_model_c_optimization_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_model_c_optimization.py"
    spec = importlib.util.spec_from_file_location("test_run_model_c_optimization", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_run_model_c_optimization_builds_features_in_stage_order(monkeypatch):
    module = _load_run_model_c_optimization_module()
    progress_messages: list[str] = []
    feature_build_calls: list[dict[str, object]] = []

    train_df = pd.DataFrame({"row_id": [10, 11, 12, 13], "is_hot": [0, 1, 0, 1]})
    test_df = pd.DataFrame({"row_id": [20, 21], "is_hot": [0, 1]})
    train_inner_df = pd.DataFrame({"row_id": [10, 11, 12], "is_hot": [0, 1, 0]})
    val_df = pd.DataFrame({"row_id": [13, 14], "is_hot": [1, 0]})

    baseline = CandidateSpec("baseline_current", {"n_estimators": 300, "scale_pos_weight": 1.0})
    challenger = CandidateSpec("challenger", {"n_estimators": 320, "scale_pos_weight": 1.1})

    monkeypatch.setattr(module, "_progress", progress_messages.append)
    monkeypatch.setattr(module, "project_paths", lambda: SimpleNamespace(raw_csv="unused.csv"))
    monkeypatch.setattr(module, "load_raw_weibo_csv", lambda path: pd.DataFrame({"is_hot": [0, 1]}))
    monkeypatch.setattr(module, "build_labels", lambda raw_df, **kwargs: (raw_df, None, None))
    monkeypatch.setattr(module, "split_dataset", lambda *args, **kwargs: (train_df, test_df))
    monkeypatch.setattr(module, "train_test_split", lambda *args, **kwargs: (train_inner_df, val_df))

    subsample_indices = [np.array([0, 2]), np.array([1])]
    monkeypatch.setattr(
        module,
        "stratified_subsample_indices",
        lambda *args, **kwargs: subsample_indices.pop(0),
    )

    def fake_build_feature_sets(df, fit=True, vectorizer=None):
        row_ids = df["row_id"].tolist()
        feature_build_calls.append(
            {
                "row_ids": row_ids,
                "fit": fit,
                "vectorizer": vectorizer,
            }
        )
        return SimpleNamespace(
            X_ab=np.arange(len(df), dtype=float).reshape(-1, 1),
            vectorizer=f"vec:{','.join(map(str, row_ids))}",
        )

    monkeypatch.setattr(module, "build_feature_sets", fake_build_feature_sets)
    monkeypatch.setattr(module, "compute_scale_pos_weight", lambda y: 1.0)
    monkeypatch.setattr(module, "build_candidate_specs", lambda base: [baseline, challenger])
    monkeypatch.setattr(module, "build_screening_candidate_specs", lambda specs, **kwargs: specs)

    stage_one_results = [
        _candidate_result("challenger", 0.91),
        _candidate_result("baseline_current", 0.70),
    ]
    stage_two_results = [
        _candidate_result("challenger", 0.95),
        _candidate_result("baseline_current", 0.80),
    ]

    def fake_run_candidate_stage(*, stage_name, X_train, X_val, **kwargs):
        if stage_name == "stage_one/subsample_screening":
            assert X_train.shape[0] == 2
            assert X_val.shape[0] == 1
            return stage_one_results
        if stage_name == "stage_two/full_validation":
            assert X_train.shape[0] == 3
            assert X_val.shape[0] == 2
            return stage_two_results
        raise AssertionError(f"unexpected stage_name: {stage_name}")

    monkeypatch.setattr(module, "_run_candidate_stage", fake_run_candidate_stage)
    monkeypatch.setattr(module, "select_stage_two_candidates", lambda *args, **kwargs: stage_two_results)
    monkeypatch.setattr(
        module,
        "_refit_best_candidate",
        lambda *args, **kwargs: {
            "refit_params": {"n_estimators": 123},
            "threshold": 0.42,
            "test_metrics": {"precision": 0.31, "recall": 0.61, "f1": 0.41, "roc_auc": 0.71},
            "test_default_metrics": {"precision": 0.28, "recall": 0.55, "f1": 0.37, "roc_auc": 0.71},
        },
    )

    report = module.main()

    assert [call["row_ids"] for call in feature_build_calls] == [
        [10, 12],
        [14],
        [10, 11, 12],
        [13, 14],
        [10, 11, 12, 13],
        [20, 21],
    ]
    assert [call["fit"] for call in feature_build_calls] == [True, False, True, False, True, False]
    assert feature_build_calls[1]["vectorizer"] == "vec:10,12"
    assert feature_build_calls[3]["vectorizer"] == "vec:10,11,12"
    assert feature_build_calls[5]["vectorizer"] == "vec:10,11,12,13"
    assert "stage_one feature build" in progress_messages
    assert "stage_two feature build" in progress_messages
    assert "final_refit feature build" in progress_messages
    assert report["best_candidate"]["name"] == "challenger"
