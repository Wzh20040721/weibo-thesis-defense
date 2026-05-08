import pandas as pd

from weibo_thesis.features import build_feature_sets
from weibo_thesis.models import (
    _fit_xgb_with_early_stopping,
    fixed_top5_sensitivity_config,
    train_model_suite,
    train_model_suite_top5_sensitivity,
)
from weibo_thesis.optimization import PredictionThresholdWrapper


def test_train_model_suite_returns_required_models_and_routes_features():
    df = pd.DataFrame(
        {
            "content_all": ["人工智能 很棒", "大模型 风险", "机器人 创新", "AI 焦虑"],
            "hour": [9, 10, 20, 21],
            "dayofweek": [1, 2, 5, 6],
            "publish_time": ["2024-01-01 09:00:00"] * 4,
            "is_hot": [0, 1, 0, 1],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    results = train_model_suite(feature_pack, df["is_hot"])

    assert {"A", "B", "C", "RF", "LGBM"} == set(results)
    assert results["A"].feature_set == "A"
    assert results["B"].feature_set == "A"
    assert results["C"].feature_set == "A+B"
    assert results["RF"].feature_set == "A"
    assert results["LGBM"].feature_set == "A"
    assert results["A"].estimator.predict(feature_pack.X_a).shape[0] == 4
    assert results["B"].estimator.predict(feature_pack.X_a).shape[0] == 4
    assert results["C"].estimator.predict(feature_pack.X_ab).shape[0] == 4
    assert results["RF"].estimator.predict(feature_pack.X_a).shape[0] == 4
    assert results["LGBM"].estimator.predict(feature_pack.X_a).shape[0] == 4


def test_train_model_suite_sets_scale_pos_weight_for_xgboost_models():
    df = pd.DataFrame(
        {
            "content_all": [
                "人工智能 很棒",
                "大模型 风险",
                "机器人 创新",
                "AI 焦虑",
                "算法 升级",
            ],
            "hour": [9, 10, 20, 21, 11],
            "dayofweek": [1, 2, 5, 6, 3],
            "publish_time": ["2024-01-01 09:00:00"] * 5,
            "is_hot": [0, 0, 0, 0, 1],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    results = train_model_suite(feature_pack, df["is_hot"])

    c_params = results["C"].estimator.estimator.get_params()

    assert results["B"].estimator.get_xgb_params()["scale_pos_weight"] == 4.0
    assert isinstance(results["C"].estimator, PredictionThresholdWrapper)
    assert c_params["n_estimators"] == 300
    assert c_params["max_depth"] == 4
    assert c_params["learning_rate"] == 0.06
    assert c_params["subsample"] == 0.9
    assert c_params["colsample_bytree"] == 0.9
    assert c_params["min_child_weight"] == 1
    assert c_params["gamma"] == 0.0
    assert c_params["reg_alpha"] == 0.0
    assert c_params["reg_lambda"] == 1.0
    assert c_params["max_delta_step"] == 0
    assert c_params["scale_pos_weight"] == 4.0


def test_train_model_suite_wraps_model_c_with_business_threshold():
    df = pd.DataFrame(
        {
            "content_all": [
                "人工智能 很棒",
                "大模型 风险",
                "机器人 创新",
                "AI 焦虑",
                "算法 升级",
                "模型 发布",
            ],
            "publish_time": ["2024-10-01 09:00:00"] * 6,
            "date": ["2024-10-01"] * 6,
            "is_hot": [0, 0, 0, 1, 1, 1],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    results = train_model_suite(feature_pack, df["is_hot"])

    assert isinstance(results["C"].estimator, PredictionThresholdWrapper)
    assert results["C"].estimator.threshold == 0.47


def test_train_model_suite_can_limit_training_to_selected_models():
    df = pd.DataFrame(
        {
            "content_all": [
                "人工智能 很棒",
                "大模型 风险",
                "机器人 创新",
                "AI 焦虑",
                "算法 升级",
                "模型 发布",
            ],
            "publish_time": ["2024-10-01 09:00:00"] * 6,
            "date": ["2024-10-01"] * 6,
            "is_hot": [0, 0, 0, 1, 1, 1],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    results = train_model_suite(feature_pack, df["is_hot"], include=("A", "C"))

    assert set(results) == {"A", "C"}
    assert results["A"].feature_set == "A"
    assert results["C"].feature_set == "A+B"


def test_train_model_suite_can_train_model_d_using_sentiment_features(monkeypatch):
    import weibo_thesis.features as feature_module

    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    df = pd.DataFrame(
        {
            "content_all": [
                " ".join(f"tok{i}" for i in range(60)),
                " ".join(f"tok{i}" for i in range(30, 90)),
                " ".join(f"tok{i}" for i in range(10, 70)),
                " ".join(f"tok{i}" for i in range(50, 110)),
            ],
            "publish_time": ["2024-10-01 09:00:00"] * 4,
            "date": ["2024-10-01"] * 4,
            "mid": ["m1", "m2", "m3", "m4"],
            "is_hot": [0, 1, 0, 1],
        }
    )

    def fake_sentiment_frame(input_df, **kwargs):
        return pd.DataFrame(
            {
                "sentiment_score": [0.1, 0.2, 0.3, 0.4],
                "sentiment_index_daily": [0.05, 0.06, 0.07, 0.08],
                "sentiment_index_monthly_mean": [0.055, 0.066, 0.077, 0.088],
            },
            index=input_df.index,
        )

    monkeypatch.setattr("weibo_thesis.features._sentiment_feature_frame", fake_sentiment_frame)

    feature_pack = build_feature_sets(df, fit=True, build_d=True)
    results = train_model_suite(feature_pack, df["is_hot"], include=("D",))

    assert set(results) == {"D"}
    assert results["D"].feature_set == "D"
    assert feature_pack.X_d is not None
    assert results["D"].estimator.predict(feature_pack.X_d).shape[0] == 4


def test_fixed_top5_sensitivity_config_returns_expected_values():
    config = fixed_top5_sensitivity_config()

    assert config["positive_rate"] == 0.05
    assert config["negative_rate"] == 0.95
    assert config["positive_class_weight"] == 10.0
    assert config["negative_class_weight"] == 1 / (2 * 0.95)
    assert config["scale_pos_weight"] == 19.0
    assert config["class_weight"] == {
        0: 1 / (2 * 0.95),
        1: 10.0,
    }


def test_train_model_suite_top5_sensitivity_uses_fixed_config_for_a_b_c():
    df = pd.DataFrame(
        {
            "content_all": [
                "智能 制造 平台",
                "算力 网络 升级",
                "模型 部署 实践",
                "机器人 产品 发布",
                "算法 服务 创新",
                "企业 AI 方案",
            ],
            "publish_time": ["2024-10-01 09:00:00"] * 6,
            "date": ["2024-10-01"] * 6,
            "is_hot": [0, 0, 0, 0, 0, 1],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    results = train_model_suite_top5_sensitivity(feature_pack, df["is_hot"], include=("A", "B", "C"))

    config = fixed_top5_sensitivity_config()
    c_params = results["C"].estimator.estimator.get_params()

    assert results["A"].estimator.get_params()["class_weight"] == config["class_weight"]
    assert results["B"].estimator.get_xgb_params()["scale_pos_weight"] == config["scale_pos_weight"]
    assert isinstance(results["C"].estimator, PredictionThresholdWrapper)
    assert c_params["scale_pos_weight"] == config["scale_pos_weight"]


def test_train_model_suite_default_path_still_uses_observed_ratio():
    df = pd.DataFrame(
        {
            "content_all": [
                "智能 制造 平台",
                "算力 网络 升级",
                "模型 部署 实践",
                "机器人 产品 发布",
                "算法 服务 创新",
                "企业 AI 方案",
            ],
            "publish_time": ["2024-10-01 09:00:00"] * 6,
            "date": ["2024-10-01"] * 6,
            "is_hot": [0, 0, 0, 0, 0, 1],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    results = train_model_suite(feature_pack, df["is_hot"], include=("A", "B", "C"))

    assert results["A"].estimator.get_params()["class_weight"] == "balanced"
    assert results["B"].estimator.get_xgb_params()["scale_pos_weight"] == 5.0
    assert results["C"].estimator.estimator.get_params()["scale_pos_weight"] == 5.0


def test_fit_xgb_with_early_stopping_preserves_zero_best_iteration(monkeypatch):
    captured_estimators = []

    class FakeXGBClassifier:
        def __init__(self, **kwargs):
            self.params = dict(kwargs)
            self.best_iteration = 0
            captured_estimators.append(self)

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = dict(kwargs)
            return self

        def predict_proba(self, X):
            rows = getattr(X, "shape", [len(X)])[0]
            return [[0.6, 0.4]] * rows

    monkeypatch.setattr("weibo_thesis.models.XGBClassifier", FakeXGBClassifier)

    X = pd.DataFrame({"f1": [0, 1, 2, 3], "f2": [1, 0, 1, 0]}).to_numpy()
    y = pd.Series([0, 1, 0, 1])
    estimator, best_n_estimators = _fit_xgb_with_early_stopping(
        X=X,
        y=y,
        params={"n_estimators": 17, "max_depth": 3},
        early_stopping_rounds=5,
    )

    assert best_n_estimators == 1
    assert estimator.params["n_estimators"] == 1
    assert len(captured_estimators) == 2


def test_train_model_suite_top5_sensitivity_applies_fixed_weight_to_model_d(monkeypatch):
    import weibo_thesis.features as feature_module

    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    df = pd.DataFrame(
        {
            "content_all": [
                " ".join(f"tok{i}" for i in range(60)),
                " ".join(f"tok{i}" for i in range(30, 90)),
                " ".join(f"tok{i}" for i in range(10, 70)),
                " ".join(f"tok{i}" for i in range(50, 110)),
            ],
            "publish_time": ["2024-10-01 09:00:00"] * 4,
            "date": ["2024-10-01"] * 4,
            "mid": ["m1", "m2", "m3", "m4"],
            "is_hot": [0, 1, 0, 1],
        }
    )

    def fake_sentiment_frame(input_df, **kwargs):
        return pd.DataFrame(
            {
                "sentiment_score": [0.1, 0.2, 0.3, 0.4],
                "sentiment_index_daily": [0.05, 0.06, 0.07, 0.08],
                "sentiment_index_monthly_mean": [0.055, 0.066, 0.077, 0.088],
            },
            index=input_df.index,
        )

    feature_pack = build_feature_sets(df, fit=True, build_d=True)
    captured = {}

    def fake_fit_xgb_with_early_stopping(*, X, y, params, early_stopping_rounds=25, sample_weight=None):
        captured["params"] = dict(params)

        class DummyEstimator:
            def predict(self, matrix):
                rows = getattr(matrix, "shape", [len(matrix)])[0]
                return [0] * rows

        return DummyEstimator(), int(params.get("n_estimators", 1))

    monkeypatch.setattr("weibo_thesis.features._sentiment_feature_frame", fake_sentiment_frame)
    monkeypatch.setattr("weibo_thesis.models._fit_xgb_with_early_stopping", fake_fit_xgb_with_early_stopping)

    train_model_suite_top5_sensitivity(feature_pack, df["is_hot"], include=("D",))

    assert captured["params"]["scale_pos_weight"] == fixed_top5_sensitivity_config()["scale_pos_weight"]
