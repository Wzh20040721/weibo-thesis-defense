from pathlib import Path

import numpy as np
import pandas as pd

from weibo_thesis.explain import (
    export_feature_importance_bar,
    summarize_shap_feature_effects,
)


def test_summarize_shap_feature_effects_returns_expected_columns_and_ranking():
    shap_values = np.asarray(
        [
            [0.40, -0.10, 0.05],
            [0.30, 0.20, -0.02],
            [-0.10, -0.30, 0.01],
        ],
        dtype=float,
    )
    total_logits = np.asarray([0.8, 0.6, -0.5], dtype=float)
    labels = np.asarray([1, 1, 0], dtype=int)

    summary = summarize_shap_feature_effects(
        shap_values=shap_values,
        total_logits=total_logits,
        feature_names=["feature_a", "feature_b", "feature_c"],
        labels=labels,
    )

    assert summary["feature"].tolist() == ["feature_a", "feature_b", "feature_c"]
    assert list(summary.columns) == [
        "feature",
        "mean_abs_shap",
        "mean_shap",
        "positive_effect_rate",
        "mean_probability_delta",
        "mean_probability_delta_hot",
        "mean_probability_delta_cold",
    ]
    assert summary.loc[0, "mean_abs_shap"] > summary.loc[1, "mean_abs_shap"]
    assert summary.loc[0, "positive_effect_rate"] == 2 / 3
    assert summary.loc[0, "mean_probability_delta_hot"] > 0
    assert summary.loc[1, "mean_probability_delta_cold"] < 0


def test_summarize_shap_feature_effects_requires_matching_dimensions():
    try:
        summarize_shap_feature_effects(
            shap_values=np.asarray([[0.1, 0.2]], dtype=float),
            total_logits=np.asarray([0.3, 0.4], dtype=float),
            feature_names=["a", "b"],
            labels=np.asarray([1], dtype=int),
        )
    except ValueError as exc:
        assert "total_logits" in str(exc)
    else:  # pragma: no cover - explicit failure branch
        raise AssertionError("expected ValueError for mismatched total_logits length")


def test_export_feature_importance_bar_writes_png(tmp_path: Path):
    summary = pd.DataFrame(
        {
            "feature": ["feature_a", "feature_b", "feature_c"],
            "mean_abs_shap": [0.3, 0.2, 0.1],
            "mean_probability_delta_hot": [0.05, 0.02, -0.01],
        }
    )

    output_png = tmp_path / "figures" / "importance.png"
    result = export_feature_importance_bar(
        summary,
        output_png,
        metric="mean_abs_shap",
        top_n=2,
        title="Test Figure",
        x_label="Importance",
    )

    assert result == output_png
    assert output_png.exists()
