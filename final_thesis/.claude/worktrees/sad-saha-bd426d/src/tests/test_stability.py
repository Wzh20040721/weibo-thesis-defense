import pandas as pd

from weibo_thesis.stability import model_order_is_consistent, summarize_multi_split_metrics


def test_summarize_multi_split_metrics_computes_mean_and_population_std():
    metrics = pd.DataFrame(
        [
            {"seed": 11, "model_id": "A", "feature_set": "A", "test_precision": 0.29, "test_recall": 0.65, "test_f1": 0.40, "test_roc_auc": 0.67},
            {"seed": 13, "model_id": "A", "feature_set": "A", "test_precision": 0.31, "test_recall": 0.66, "test_f1": 0.41, "test_roc_auc": 0.68},
            {"seed": 11, "model_id": "B", "feature_set": "A", "test_precision": 0.32, "test_recall": 0.54, "test_f1": 0.41, "test_roc_auc": 0.69},
            {"seed": 13, "model_id": "B", "feature_set": "A", "test_precision": 0.33, "test_recall": 0.55, "test_f1": 0.42, "test_roc_auc": 0.70},
            {"seed": 11, "model_id": "C", "feature_set": "A+B", "test_precision": 0.30, "test_recall": 0.72, "test_f1": 0.43, "test_roc_auc": 0.72},
            {"seed": 13, "model_id": "C", "feature_set": "A+B", "test_precision": 0.31, "test_recall": 0.73, "test_f1": 0.44, "test_roc_auc": 0.73},
        ]
    )

    summary = summarize_multi_split_metrics(metrics)

    assert summary["model_id"].tolist() == ["A", "B", "C"]

    row_c = summary.loc[summary["model_id"] == "C"].iloc[0]
    assert row_c["split_count"] == 2
    assert row_c["feature_set"] == "A+B"
    assert row_c["test_f1_mean"] == 0.435
    assert row_c["test_f1_std"] == 0.005
    assert row_c["test_roc_auc_mean"] == 0.725
    assert row_c["test_roc_auc_std"] == 0.005


def test_model_order_is_consistent_checks_expected_model_ranking():
    summary = pd.DataFrame(
        [
            {"model_id": "A", "test_f1_mean": 0.40},
            {"model_id": "B", "test_f1_mean": 0.41},
            {"model_id": "C", "test_f1_mean": 0.43},
        ]
    )

    assert model_order_is_consistent(summary, metric="test_f1_mean", expected_order=("C", "B", "A")) is True
    assert model_order_is_consistent(summary, metric="test_f1_mean", expected_order=("B", "C", "A")) is False
