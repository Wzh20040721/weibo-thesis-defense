from pathlib import Path

from weibo_thesis.evaluate import evaluate_binary_classifier, metrics_frame
from weibo_thesis.explain import export_tree_shap_summary
from weibo_thesis.optimization import PredictionThresholdWrapper
from weibo_thesis.plots import ensure_artifact_layout


def test_ensure_artifact_layout_creates_required_directories(tmp_path: Path):
    layout = ensure_artifact_layout(tmp_path)

    assert layout["tables_dir"].exists()
    assert layout["figures_dir"].exists()
    assert layout["logs_dir"].exists()


def test_evaluate_binary_classifier_returns_named_metrics():
    class PerfectModel:
        def predict(self, X):
            return [0, 1, 0, 1]

        def predict_proba(self, X):
            return [
                [0.9, 0.1],
                [0.1, 0.9],
                [0.8, 0.2],
                [0.2, 0.8],
            ]

    metrics = evaluate_binary_classifier(
        PerfectModel(),
        X_test=[[0], [1], [0], [1]],
        y_test=[0, 1, 0, 1],
    )

    assert set(metrics) == {
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "precision_at_top5pct",
        "precision_at_top10pct",
    }
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["precision_at_top5pct"] == 1.0
    assert metrics["precision_at_top10pct"] == 1.0


def test_metrics_frame_sorts_rows_by_model_id():
    frame = metrics_frame(
        [
            {"model_id": "B", "f1": 0.7},
            {"model_id": "A", "f1": 0.9},
        ]
    )

    assert frame["model_id"].tolist() == ["A", "B"]
    assert frame.index.tolist() == [0, 1]


def test_export_tree_shap_summary_creates_parent_dir_and_closes_figure(tmp_path: Path, monkeypatch):
    calls: dict[str, object] = {}

    class FakeExplanation:
        pass

    class FakeExplainer:
        def __init__(self, model):
            calls["model"] = model

        def __call__(self, X_sample):
            calls["sample"] = X_sample
            return FakeExplanation()

    def fake_beeswarm(shap_values, show=False):
        calls["beeswarm_values"] = shap_values
        calls["beeswarm_show"] = show

    def fake_savefig(path, dpi=None, bbox_inches=None):
        calls["saved_path"] = Path(path)
        Path(path).write_bytes(b"fake-png")

    def fake_close(*args, **kwargs):
        calls["closed"] = True

    monkeypatch.setattr("weibo_thesis.explain.shap.TreeExplainer", FakeExplainer)
    monkeypatch.setattr("weibo_thesis.explain.shap.plots.beeswarm", fake_beeswarm)
    monkeypatch.setattr("weibo_thesis.explain.plt.savefig", fake_savefig)
    monkeypatch.setattr("weibo_thesis.explain.plt.close", fake_close)

    output_png = tmp_path / "nested" / "shap" / "summary.png"
    result = export_tree_shap_summary(model="dummy-model", X_sample=[[1, 2]], output_png=output_png)

    assert result == output_png
    assert output_png.exists()
    assert output_png.parent.exists()
    assert calls["model"] == "dummy-model"
    assert calls["sample"] == [[1, 2]]
    assert isinstance(calls["beeswarm_values"], FakeExplanation)
    assert calls["beeswarm_show"] is False
    assert calls["closed"] is True


def test_export_tree_shap_summary_unwraps_prediction_threshold_wrapper(tmp_path: Path, monkeypatch):
    calls: dict[str, object] = {}

    class FakeInnerEstimator:
        pass

    class FakeExplanation:
        pass

    class FakeExplainer:
        def __init__(self, model):
            calls["model"] = model

        def __call__(self, X_sample):
            calls["sample"] = X_sample
            return FakeExplanation()

    def fake_beeswarm(shap_values, show=False):
        calls["beeswarm_values"] = shap_values
        calls["beeswarm_show"] = show

    def fake_savefig(path, dpi=None, bbox_inches=None):
        calls["saved_path"] = Path(path)
        Path(path).write_bytes(b"fake-png")

    monkeypatch.setattr("weibo_thesis.explain.shap.TreeExplainer", FakeExplainer)
    monkeypatch.setattr("weibo_thesis.explain.shap.plots.beeswarm", fake_beeswarm)
    monkeypatch.setattr("weibo_thesis.explain.plt.savefig", fake_savefig)

    output_png = tmp_path / "wrapped" / "shap" / "summary.png"
    result = export_tree_shap_summary(
        model=PredictionThresholdWrapper(estimator=FakeInnerEstimator(), threshold=0.53),
        X_sample=[[1, 2]],
        output_png=output_png,
    )

    assert result == output_png
    assert output_png.exists()
    assert isinstance(calls["model"], FakeInnerEstimator)
    assert calls["beeswarm_show"] is False
