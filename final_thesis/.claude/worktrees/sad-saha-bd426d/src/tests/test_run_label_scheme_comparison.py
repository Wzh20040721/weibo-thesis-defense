from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_label_scheme_comparison.py"
    spec = importlib.util.spec_from_file_location("run_label_scheme_comparison", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_label_scheme_comparison_uses_shared_row_split_and_writes_outputs(monkeypatch, tmp_path):
    module = _load_module()
    raw_df = pd.DataFrame(
        {
            "content_all": [f"text {i}" for i in range(10)],
            "publish_time": ["2024-01-01 09:00:00"] * 10,
            "date": ["2024-01-01"] * 10,
            "year": [2024] * 10,
            "month": [1] * 10,
            "hour": list(range(10)),
            "dayofweek": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
            "star_num": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "comment_num": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "retweet_num": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        }
    )
    raw_csv = tmp_path / "raw.csv"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    train_calls: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    def fake_split_dataset(df, *, target_column="is_hot", test_size=0.2, random_state=42):
        train_df = df.iloc[[0, 1, 4, 5, 8, 9]].copy()
        test_df = df.iloc[[2, 3, 6, 7]].copy()
        return train_df, test_df

    def fake_build_top5_labels(df, *args, **kwargs):
        labeled = df.copy()
        labeled["interaction_total"] = 0.0
        labeled["new_weight_retweet"] = 0.3
        labeled["new_weight_comment"] = 0.3
        labeled["new_weight_star"] = 0.4
        labeled["new_heat_score"] = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        labeled["new_heat_label"] = [1, 0, 1, 0, 1, 0, 0, 1, 0, 1]
        labeled.attrs["new_interaction_quantile"] = 0.95
        labeled.attrs["new_interaction_threshold"] = 1.0
        labeled.attrs["new_label_quantile"] = 0.95
        return labeled, {"retweet_num": 0.3, "comment_num": 0.3, "star_num": 0.4}, 7.0

    def fake_train_model_suite(feature_pack, y, *, include=None):
        train_calls.append(("old", tuple(y.index.tolist()), tuple(include or ())))
        return {}

    def fake_train_model_suite_top5_sensitivity(feature_pack, y, *, include=None):
        train_calls.append(("new", tuple(y.index.tolist()), tuple(include or ())))
        return {}

    def fake_build_feature_sets(df, **kwargs):
        class DummyPack:
            X_a = None
            X_ab = None
            X_d = None
            vectorizer = None
            text_svd = None
            extra_feature_names = []
            feature_names_a = []
            feature_names_ab = []
            feature_names_d = []

        return DummyPack()

    def fake_evaluate_models(trained_models, train_pack, test_pack, train_df, test_df, *, scheme):
        return pd.DataFrame(
            [
                {
                    "scheme": scheme,
                    "model_id": "A",
                    "feature_set": "A",
                    "train_accuracy": 0.8,
                    "train_precision": 0.8,
                    "train_recall": 0.8,
                    "train_f1": 0.8,
                    "train_roc_auc": 0.8,
                    "train_pr_auc": 0.8,
                    "test_accuracy": 0.7,
                    "test_precision": 0.7,
                    "test_recall": 0.7,
                    "test_f1": 0.7,
                    "test_roc_auc": 0.7,
                    "test_pr_auc": 0.7,
                    "train_rows": len(train_df),
                    "test_rows": len(test_df),
                }
            ]
        )

    monkeypatch.setattr(module, "build_feature_sets", fake_build_feature_sets)
    monkeypatch.setattr(module, "build_top5_labels", fake_build_top5_labels)
    monkeypatch.setattr(module, "split_dataset", fake_split_dataset)
    monkeypatch.setattr(module, "train_model_suite", fake_train_model_suite)
    monkeypatch.setattr(
        module,
        "train_model_suite_top5_sensitivity",
        fake_train_model_suite_top5_sensitivity,
    )
    monkeypatch.setattr(module, "_evaluate_models", fake_evaluate_models)

    result = module.run_label_scheme_comparison(raw_csv=raw_csv, output_root=tmp_path / "analysis")

    assert [call[0] for call in train_calls] == ["old", "new"]
    assert train_calls[0][1] == train_calls[1][1]
    assert result["labeled_csv"].exists()
    assert result["master_metrics_csv"].exists()
    assert result["thresholds_weights_csv"].exists()
    assert result["label_distribution_csv"].exists()
    assert result["comparison_pivot_csv"].exists()
    assert result["summary_markdown"].exists()

    master = pd.read_csv(result["master_metrics_csv"])
    assert set(master["scheme"]) == {"old", "new"}

    distribution = pd.read_csv(result["label_distribution_csv"])
    assert {"scheme", "split", "label", "count", "rate"}.issubset(distribution.columns)

    summary_text = Path(result["summary_markdown"]).read_text(encoding="utf-8")
    assert "master_metrics.csv" in summary_text
    assert "thresholds_weights_summary.csv" in summary_text


def test_run_label_scheme_comparison_fails_fast_when_new_train_split_lacks_both_classes(monkeypatch, tmp_path):
    module = _load_module()
    raw_df = pd.DataFrame(
        {
            "content_all": [f"text {i}" for i in range(6)],
            "publish_time": ["2024-01-01 09:00:00"] * 6,
            "date": ["2024-01-01"] * 6,
            "year": [2024] * 6,
            "month": [1] * 6,
            "hour": list(range(6)),
            "dayofweek": [1, 1, 1, 2, 2, 2],
            "star_num": [1, 2, 3, 4, 5, 6],
            "comment_num": [0, 1, 0, 1, 0, 1],
            "retweet_num": [0, 0, 1, 1, 2, 2],
        }
    )
    raw_csv = tmp_path / "raw.csv"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    def fake_split_dataset(df, *, target_column="is_hot", test_size=0.2, random_state=42):
        train_df = df.iloc[:4].copy()
        test_df = df.iloc[4:].copy()
        return train_df, test_df

    def fake_build_top5_labels(df, *args, **kwargs):
        labeled = df.copy()
        labeled["interaction_total"] = 0.0
        labeled["new_weight_retweet"] = 0.3
        labeled["new_weight_comment"] = 0.3
        labeled["new_weight_star"] = 0.4
        labeled["new_heat_score"] = [10, 9, 8, 7, 6, 5]
        labeled["new_heat_label"] = [1, 1, 1, 1, 0, 1]
        labeled.attrs["new_interaction_quantile"] = 0.95
        labeled.attrs["new_interaction_threshold"] = 1.0
        labeled.attrs["new_label_quantile"] = 0.95
        return labeled, {"retweet_num": 0.3, "comment_num": 0.3, "star_num": 0.4}, 7.0

    monkeypatch.setattr(module, "split_dataset", fake_split_dataset)
    monkeypatch.setattr(module, "build_top5_labels", fake_build_top5_labels)
    monkeypatch.setattr(module, "build_feature_sets", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should fail before feature building")))
    monkeypatch.setattr(module, "train_model_suite", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should fail before training old models")))
    monkeypatch.setattr(module, "train_model_suite_top5_sensitivity", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should fail before training new models")))

    try:
        module.run_label_scheme_comparison(raw_csv=raw_csv, output_root=tmp_path / "analysis")
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("expected run_label_scheme_comparison to fail when new-train split is single-class")

    assert "new label" in message
    assert "train" in message
    assert "both classes" in message
