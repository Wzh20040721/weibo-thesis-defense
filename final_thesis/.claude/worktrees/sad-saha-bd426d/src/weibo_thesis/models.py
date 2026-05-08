from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .features import FeaturePack
from .optimization import PredictionThresholdWrapper


@dataclass(frozen=True)
class TrainedModel:
    model_id: str
    estimator: Any
    feature_set: str


FIXED_TOP5_POSITIVE_RATE = 0.05


class SparseFriendlyLGBMClassifier(LGBMClassifier):
    def fit(self, X, y, **kwargs):
        fitted = super().fit(X, y, **kwargs)
        if hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        return fitted

    def predict(self, X, **kwargs):
        proba = self.predict_proba(X, **kwargs)
        return (proba[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X, **kwargs):
        kwargs.pop("validate_features", None)
        proba = np.asarray(self.booster_.predict(X, validate_features=False, **kwargs))
        if proba.ndim == 1:
            return np.column_stack([1.0 - proba, proba])
        return proba


def _fit(estimator: Any, X, y, **fit_kwargs):
    try:
        return estimator.fit(X, np.asarray(y), **fit_kwargs)
    except PermissionError:
        # Some restricted Windows environments block the IPC primitives used by joblib,
        # which makes certain sklearn estimators fail when n_jobs > 1. Fall back to
        # single-threaded training for robustness (unit tests should still pass).
        try:
            get_params = getattr(estimator, "get_params", None)
            set_params = getattr(estimator, "set_params", None)
            if callable(get_params) and callable(set_params):
                params = get_params(deep=False)
                if "n_jobs" in params and params.get("n_jobs") not in (None, 1):
                    estimator = set_params(n_jobs=1)
                    return estimator.fit(X, np.asarray(y), **fit_kwargs)
        except Exception:
            pass
        raise


def _model_n_jobs() -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(8, cpu_count // 2))


def _scale_pos_weight(y) -> float:
    labels = np.asarray(y)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives <= 0 or negatives <= 0:
        return 1.0
    return float(negatives / positives)


def fixed_top5_sensitivity_config(*, positive_rate: float = FIXED_TOP5_POSITIVE_RATE) -> dict[str, Any]:
    positive_rate = float(positive_rate)
    negative_rate = float(1.0 - positive_rate)
    positive_class_weight = float(1.0 / (2.0 * positive_rate))
    negative_class_weight = float(1.0 / (2.0 * negative_rate))
    return {
        "positive_rate": positive_rate,
        "negative_rate": negative_rate,
        "positive_class_weight": positive_class_weight,
        "negative_class_weight": negative_class_weight,
        "scale_pos_weight": float(round(negative_rate / positive_rate, 10)),
        "class_weight": {
            0: negative_class_weight,
            1: positive_class_weight,
        },
        "catboost_class_weights": [negative_class_weight, positive_class_weight],
    }


def _resolved_sensitivity_config(sensitivity_config: dict[str, Any] | None) -> dict[str, Any] | None:
    if sensitivity_config is None:
        return None
    return dict(sensitivity_config)


def _resolve_scale_pos_weight(y, sensitivity_config: dict[str, Any] | None) -> float:
    if sensitivity_config is not None:
        return float(sensitivity_config["scale_pos_weight"])
    return _scale_pos_weight(y)


def _resolve_logistic_class_weight(sensitivity_config: dict[str, Any] | None):
    if sensitivity_config is not None:
        return dict(sensitivity_config["class_weight"])
    return "balanced"


def _resolve_rf_class_weight(sensitivity_config: dict[str, Any] | None):
    if sensitivity_config is not None:
        return dict(sensitivity_config["class_weight"])
    return "balanced_subsample"


def _resolve_lgbm_class_weight(sensitivity_config: dict[str, Any] | None):
    if sensitivity_config is not None:
        return dict(sensitivity_config["class_weight"])
    return "balanced"


def _resolve_catboost_class_weights(sensitivity_config: dict[str, Any] | None):
    if sensitivity_config is not None:
        return list(sensitivity_config["catboost_class_weights"])
    return None


def _fit_model_c(feature_ab, y, scale_pos_weight: float):
    estimator = _fit(
        XGBClassifier(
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
            scale_pos_weight=scale_pos_weight * 1.0,
            random_state=42,
            n_jobs=_model_n_jobs(),
            eval_metric="logloss",
            tree_method="hist",
        ),
        feature_ab,
        y,
    )
    return PredictionThresholdWrapper(estimator=estimator, threshold=0.47)


def _split_train_val(X, y, *, test_size: float = 0.2):
    y_arr = np.asarray(y)
    indices = np.arange(len(y_arr))
    if len(indices) < 3:
        return indices, np.asarray([], dtype=int)

    classes, counts = np.unique(y_arr, return_counts=True)
    stratify = y_arr if len(classes) >= 2 and int(counts.min()) >= 2 else None

    # Ensure the validation split can contain at least one example per class when stratifying.
    if stratify is not None:
        required_val = int(len(classes))
        requested_val = max(1, int(round(float(test_size) * len(indices))))
        requested_val = max(requested_val, required_val)
        if requested_val >= len(indices):
            return indices, np.asarray([], dtype=int)
        test_size = float(requested_val) / float(len(indices))

    try:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=42,
            stratify=stratify,
        )
    except ValueError:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=42,
            stratify=None,
        )
    return train_idx, val_idx


def _fit_xgb_with_early_stopping(
    *,
    X,
    y,
    params: dict[str, Any],
    early_stopping_rounds: int = 25,
    sample_weight: np.ndarray | None = None,
) -> tuple[XGBClassifier, int]:
    y_arr = np.asarray(y)
    train_idx, val_idx = _split_train_val(X, y_arr, test_size=0.2)
    if val_idx.size == 0:
        estimator = XGBClassifier(
            random_state=42,
            n_jobs=_model_n_jobs(),
            eval_metric="logloss",
            tree_method="hist",
            **params,
        )
        if sample_weight is not None:
            _fit(estimator, X, y_arr, sample_weight=np.asarray(sample_weight, dtype=float))
        else:
            _fit(estimator, X, y_arr)
        return estimator, int(params.get("n_estimators", 1))
    X_train = X[train_idx]
    y_train = y_arr[train_idx]
    X_val = X[val_idx]
    y_val = y_arr[val_idx]

    estimator = XGBClassifier(
        random_state=42,
        n_jobs=_model_n_jobs(),
        eval_metric="logloss",
        tree_method="hist",
        **params,
    )
    fit_kwargs: dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        weight_arr = np.asarray(sample_weight, dtype=float)
        fit_kwargs["sample_weight"] = weight_arr[train_idx]
        fit_kwargs["sample_weight_eval_set"] = [weight_arr[val_idx]]
    try:
        estimator.fit(X_train, y_train, early_stopping_rounds=early_stopping_rounds, **fit_kwargs)
    except TypeError:
        estimator.set_params(early_stopping_rounds=early_stopping_rounds)
        estimator.fit(X_train, y_train, **fit_kwargs)

    raw_best_iteration = getattr(estimator, "best_iteration", None)
    if raw_best_iteration is None:
        best_iteration = int(params.get("n_estimators", 1) - 1)
    else:
        best_iteration = int(raw_best_iteration)
    best_n_estimators = max(1, best_iteration + 1)

    final_params = dict(params)
    final_params["n_estimators"] = best_n_estimators
    final_estimator = XGBClassifier(
        random_state=42,
        n_jobs=_model_n_jobs(),
        eval_metric="logloss",
        tree_method="hist",
        **final_params,
    )
    if sample_weight is not None:
        _fit(final_estimator, X, y_arr, sample_weight=np.asarray(sample_weight, dtype=float))
    else:
        _fit(final_estimator, X, y_arr)
    return final_estimator, best_n_estimators


def fit_model_e_with_mining(
    X_ab,
    y,
    *,
    hard_negative_threshold: float = 0.6,
    hard_negative_weight: float = 1.8,
    scale_pos_weight: float | None = None,
) -> tuple[Any, int]:
    y_arr = np.asarray(y)
    base_params = {
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.06,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "scale_pos_weight": float(scale_pos_weight if scale_pos_weight is not None else _scale_pos_weight(y_arr)) * 1.0,
        "max_delta_step": 0,
    }
    base_model, base_best_iter = _fit_xgb_with_early_stopping(
        X=X_ab, y=y_arr, params=base_params, early_stopping_rounds=30
    )
    probs = np.asarray(base_model.predict_proba(X_ab))[:, 1]
    hard_negatives = (y_arr == 0) & (probs > hard_negative_threshold)
    sample_weight = np.ones(len(y_arr), dtype=float)
    sample_weight[hard_negatives] *= float(hard_negative_weight)

    mined_model, mined_best_iter = _fit_xgb_with_early_stopping(
        X=X_ab,
        y=y_arr,
        params=base_params,
        early_stopping_rounds=30,
        sample_weight=sample_weight,
    )
    # Report best_iteration from the mined stage.
    return mined_model, mined_best_iter


class CatBoostFeatureAdapter:
    def __init__(self, *, n_components: int = 20) -> None:
        from sklearn.decomposition import TruncatedSVD

        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.n_components = int(n_components)

    def fit(self, feature_pack: FeaturePack) -> "CatBoostFeatureAdapter":
        X_text = _tfidf_slice(feature_pack.X_a, feature_pack.feature_names_a)
        n_features = int(getattr(X_text, "shape", (0, 0))[1])
        if n_features <= 1:
            # Keep the adapter usable even in tiny synthetic / unit-test matrices.
            self.n_components = 1
            from sklearn.decomposition import TruncatedSVD

            self._svd = TruncatedSVD(n_components=1, random_state=42)
            self._svd.fit(X_text)
            return self

        desired = int(self.n_components)
        clamped = max(1, min(desired, n_features - 1))
        if clamped != desired:
            self.n_components = clamped
            from sklearn.decomposition import TruncatedSVD

            self._svd = TruncatedSVD(n_components=clamped, random_state=42)
        self._svd.fit(X_text)
        return self

    def transform(self, feature_pack: FeaturePack):
        import pandas as pd

        X_text = _tfidf_slice(feature_pack.X_a, feature_pack.feature_names_a)
        text_components = self._svd.transform(X_text)
        base = _extract_meta_base(feature_pack)
        is_holiday = _extract_named_column(feature_pack, "extra__is_holiday")
        dayofweek = base[:, 0].astype(int)
        is_am = base[:, 1].astype(int)
        is_weekend = base[:, 2].astype(float)
        holiday = is_holiday.astype(int)
        X = np.column_stack([text_components, dayofweek, is_am, holiday, is_weekend])
        columns = [f"svd__pc{i:02d}" for i in range(1, text_components.shape[1] + 1)] + [
            "dayofweek",
            "is_am",
            "is_holiday",
            "is_weekend",
        ]
        frame = pd.DataFrame(X, columns=columns)
        # Ensure categorical columns are integer-like for CatBoost.
        frame["dayofweek"] = frame["dayofweek"].round().astype(int)
        frame["is_am"] = frame["is_am"].round().astype(int)
        frame["is_holiday"] = frame["is_holiday"].round().astype(int)
        frame["is_weekend"] = frame["is_weekend"].astype(float)
        return frame

    @property
    def cat_feature_indices(self) -> list[int]:
        # dayofweek, is_am, is_holiday
        return [self.n_components, self.n_components + 1, self.n_components + 2]


def _tfidf_slice(X, feature_names: list[str]):
    meta_count = len([name for name in feature_names if name.startswith("meta__")])
    text_cols = max(0, len(feature_names) - meta_count)
    return X[:, :text_cols]


def _extract_meta_base(feature_pack: FeaturePack) -> np.ndarray:
    # BASE_FEATURE_COLUMNS = ["dayofweek", "is_am", "is_weekend"] appended at the end of X_a.
    X = feature_pack.X_a
    base = X[:, -3:]
    return np.asarray(base.toarray(), dtype=float)


def _extract_named_column(feature_pack: FeaturePack, feature_name: str) -> np.ndarray:
    names = feature_pack.feature_names_ab
    try:
        idx = names.index(feature_name)
    except ValueError:
        return np.zeros((feature_pack.X_ab.shape[0],), dtype=float)
    col = feature_pack.X_ab[:, idx]
    return np.asarray(col.toarray().reshape(-1), dtype=float)


class TwoStageClassifier:
    def __init__(self, *, target_recall: float = 0.98, scale_pos_weight: float | None = None) -> None:
        self.target_recall = float(target_recall)
        self.scale_pos_weight = None if scale_pos_weight is None else float(scale_pos_weight)
        self.stage1: Any | None = None
        self.stage2: Any | None = None
        self.stage1_threshold: float = 0.5
        self.stage1_best_iteration: int | None = None
        self.stage2_best_iteration: int | None = None

    def fit(self, feature_pack: FeaturePack, y) -> "TwoStageClassifier":
        if feature_pack.X_d is None:
            raise ValueError("FeaturePack.X_d is required for Model H (build_feature_sets(..., build_d=True)).")

        y_arr = np.asarray(y)
        X_stage1 = feature_pack.X_ab
        X_stage2 = feature_pack.X_d
        scale_pos_weight = float(self.scale_pos_weight if self.scale_pos_weight is not None else _scale_pos_weight(y_arr))

        stage1_params = {
            "n_estimators": 150,
            "max_depth": 4,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
            "scale_pos_weight": scale_pos_weight * 2.0,
        }
        stage1_model, stage1_best_iter = _fit_xgb_with_early_stopping(
            X=X_stage1,
            y=y_arr,
            params=stage1_params,
            early_stopping_rounds=25,
        )
        self.stage1 = stage1_model
        self.stage1_best_iteration = stage1_best_iter

        # Choose threshold on a validation split to keep high recall.
        _, val_idx = _split_train_val(X_stage1, y_arr, test_size=0.2)
        val_probs = np.asarray(stage1_model.predict_proba(X_stage1[val_idx]))[:, 1]
        y_val = y_arr[val_idx]
        thresholds = np.unique(np.round(val_probs, 6))
        thresholds.sort()
        best = 0.0
        for thr in thresholds[::-1]:
            pred = (val_probs >= thr).astype(int)
            tp = int(((pred == 1) & (y_val == 1)).sum())
            fn = int(((pred == 0) & (y_val == 1)).sum())
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            if recall >= self.target_recall:
                best = float(thr)
                break
        self.stage1_threshold = float(best or 0.5)

        gate_mask = np.asarray(stage1_model.predict_proba(X_stage1))[:, 1] >= self.stage1_threshold
        gated_X2 = X_stage2[gate_mask]
        gated_y = y_arr[gate_mask]
        if len(gated_y) < 2000:
            gated_X2 = X_stage2
            gated_y = y_arr

        stage2_params = {
            "n_estimators": 250,
            "max_depth": 4,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
            "scale_pos_weight": scale_pos_weight * 1.0,
        }
        stage2_model, stage2_best_iter = _fit_xgb_with_early_stopping(
            X=gated_X2,
            y=gated_y,
            params=stage2_params,
            early_stopping_rounds=30,
        )
        self.stage2 = stage2_model
        self.stage2_best_iteration = stage2_best_iter
        return self

    def predict_proba(self, feature_pack: FeaturePack) -> np.ndarray:
        if self.stage1 is None or self.stage2 is None:
            raise ValueError("TwoStageClassifier must be fitted before prediction.")
        if feature_pack.X_d is None:
            raise ValueError("FeaturePack.X_d is required for Model H prediction.")
        stage1_probs = np.asarray(self.stage1.predict_proba(feature_pack.X_ab))[:, 1]
        gate = stage1_probs >= self.stage1_threshold
        stage2_probs = np.zeros_like(stage1_probs, dtype=float)
        if gate.any():
            stage2_probs[gate] = np.asarray(self.stage2.predict_proba(feature_pack.X_d[gate]))[:, 1]
        final = stage1_probs * stage2_probs
        return np.column_stack([1.0 - final, final])

    def predict(self, feature_pack: FeaturePack) -> np.ndarray:
        proba = self.predict_proba(feature_pack)[:, 1]
        return (proba >= 0.5).astype(int)


class StackingEnsemble:
    def __init__(self, *, base_models: dict[str, Any], meta_class_weight: Any = "balanced") -> None:
        self.base_models = base_models
        self.meta_class_weight = meta_class_weight
        self.meta: LogisticRegression | None = None

    def fit(self, feature_pack: FeaturePack, y) -> "StackingEnsemble":
        y_arr = np.asarray(y)
        base_names = ["C", "F", "H"]
        missing = [name for name in base_names if name not in self.base_models]
        if missing:
            raise ValueError(f"StackingEnsemble requires base models: {missing}")

        train_idx, val_idx = _split_train_val(feature_pack.X_ab, y_arr, test_size=0.2)

        def prob(name: str, idx: np.ndarray) -> np.ndarray:
            model = self.base_models[name]
            if name == "C":
                return np.asarray(model.predict_proba(feature_pack.X_ab[idx]))[:, 1]
            sub_pack = FeaturePack(
                X_a=feature_pack.X_a[idx],
                X_ab=feature_pack.X_ab[idx],
                X_d=feature_pack.X_d[idx] if feature_pack.X_d is not None else None,
                vectorizer=feature_pack.vectorizer,
                text_svd=feature_pack.text_svd,
                extra_feature_names=feature_pack.extra_feature_names,
                feature_names_a=feature_pack.feature_names_a,
                feature_names_ab=feature_pack.feature_names_ab,
                feature_names_d=feature_pack.feature_names_d,
            )
            return np.asarray(model.predict_proba(sub_pack))[:, 1]

        # IMPORTANT: Do NOT refit base models in-place here.
        # StackingEnsemble is trained after the base suite, and must not mutate Model C/F/H
        # (otherwise including G would silently change the evaluation of other models).
        X_meta = np.column_stack([prob("C", val_idx), prob("F", val_idx), prob("H", val_idx)])
        meta = LogisticRegression(
            max_iter=1000,
            class_weight=self.meta_class_weight,
            random_state=42,
            solver="liblinear",
        )
        meta.fit(X_meta, y_arr[val_idx])
        self.meta = meta
        return self

    def predict_proba(self, feature_pack: FeaturePack) -> np.ndarray:
        if self.meta is None:
            raise ValueError("StackingEnsemble must be fitted before prediction.")
        base_probs = []
        for name in ["C", "F", "H"]:
            model = self.base_models[name]
            if name == "C":
                base_probs.append(np.asarray(model.predict_proba(feature_pack.X_ab))[:, 1])
            else:
                base_probs.append(np.asarray(model.predict_proba(feature_pack))[:, 1])
        X_meta = np.column_stack(base_probs)
        final = np.asarray(self.meta.predict_proba(X_meta))[:, 1]
        return np.column_stack([1.0 - final, final])

    def predict(self, feature_pack: FeaturePack) -> np.ndarray:
        proba = self.predict_proba(feature_pack)[:, 1]
        return (proba >= 0.5).astype(int)


def _train_model_suite_impl(
    feature_pack: FeaturePack,
    y,
    *,
    include: tuple[str, ...] | list[str] | set[str] | None = None,
    sensitivity_config: dict[str, Any] | None = None,
) -> dict[str, TrainedModel]:
    feature_a = feature_pack.X_a
    feature_ab = feature_pack.X_ab
    resolved_config = _resolved_sensitivity_config(sensitivity_config)
    scale_pos_weight = _resolve_scale_pos_weight(y, resolved_config)
    logistic_class_weight = _resolve_logistic_class_weight(resolved_config)
    rf_class_weight = _resolve_rf_class_weight(resolved_config)
    lgbm_class_weight = _resolve_lgbm_class_weight(resolved_config)
    catboost_class_weights = _resolve_catboost_class_weights(resolved_config)

    include_set = set(include or ("A", "B", "C", "RF", "LGBM"))
    models: dict[str, TrainedModel] = {}

    if "A" in include_set:
        print("[train_model_suite] Training model A", flush=True)
        models["A"] = TrainedModel(
            model_id="A",
            estimator=_fit(
                LogisticRegression(
                    max_iter=1000,
                    class_weight=logistic_class_weight,
                    random_state=42,
                    solver="liblinear",
                ),
                feature_a,
                y,
            ),
            feature_set="A",
        )

    if "B" in include_set:
        print("[train_model_suite] Training model B", flush=True)
        models["B"] = TrainedModel(
            model_id="B",
            estimator=_fit(
                XGBClassifier(
                    n_estimators=40,
                    max_depth=4,
                    learning_rate=0.1,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    n_jobs=_model_n_jobs(),
                    eval_metric="logloss",
                    tree_method="hist",
                ),
                feature_a,
                y,
            ),
            feature_set="A",
        )

    if "C" in include_set:
        print("[train_model_suite] Training model C", flush=True)
        models["C"] = TrainedModel(
            model_id="C",
            estimator=_fit_model_c(feature_ab, y, scale_pos_weight),
            feature_set="A+B",
        )

    if "D" in include_set:
        print("[train_model_suite] Training model D", flush=True)
        if feature_pack.X_d is None:
            raise ValueError("Model D requires FeaturePack.X_d. Build features with build_feature_sets(..., build_d=True).")
        d_params = {
            "n_estimators": 250,
            "max_depth": 4,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
            "scale_pos_weight": scale_pos_weight * 1.0,
        }
        d_model, best_iter = _fit_xgb_with_early_stopping(
            X=feature_pack.X_d,
            y=y,
            params=d_params,
            early_stopping_rounds=35,
        )
        models["D"] = TrainedModel(model_id="D", estimator=d_model, feature_set="D")

    if "E" in include_set:
        print("[train_model_suite] Training model E", flush=True)
        e_model, best_iter = fit_model_e_with_mining(feature_ab, y, scale_pos_weight=scale_pos_weight)
        models["E"] = TrainedModel(model_id="E", estimator=e_model, feature_set="A+B")

    if "F" in include_set:
        print("[train_model_suite] Training model F", flush=True)
        from catboost import CatBoostClassifier

        adapter = CatBoostFeatureAdapter(n_components=20)
        adapter.fit(feature_pack)
        X_f = adapter.transform(feature_pack)
        y_arr = np.asarray(y)
        train_idx, val_idx = _split_train_val(X_f, y_arr, test_size=0.2)
        cat_features = adapter.cat_feature_indices
        cat_model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=False,
            auto_class_weights=None if catboost_class_weights is not None else "Balanced",
            class_weights=catboost_class_weights,
            od_type="Iter",
            od_wait=30,
        )
        cat_model.fit(
            X_f.iloc[train_idx],
            y_arr[train_idx],
            cat_features=cat_features,
            eval_set=(X_f.iloc[val_idx], y_arr[val_idx]),
            use_best_model=True,
        )
        best_iter = int(getattr(cat_model, "get_best_iteration", lambda: 0)() or 0)
        final_iterations = max(1, best_iter + 1)
        cat_final = CatBoostClassifier(
            iterations=final_iterations,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=False,
            auto_class_weights=None if catboost_class_weights is not None else "Balanced",
            class_weights=catboost_class_weights,
        )
        cat_final.fit(X_f, y_arr, cat_features=cat_features)
        models["F"] = TrainedModel(
            model_id="F",
            estimator=_WrappedAdapterEstimator((adapter, cat_final)),
            feature_set="PACK",
        )

    if "H" in include_set:
        print("[train_model_suite] Training model H", flush=True)
        two_stage = TwoStageClassifier(target_recall=0.98, scale_pos_weight=scale_pos_weight).fit(feature_pack, y)
        models["H"] = TrainedModel(model_id="H", estimator=two_stage, feature_set="PACK")

    if "G" in include_set:
        print("[train_model_suite] Training model G", flush=True)
        # Ensure base models exist (C, F, H). If not explicitly included, train minimal versions here.
        if "C" not in models:
            models["C"] = TrainedModel(
                model_id="C",
                estimator=_fit_model_c(feature_ab, y, scale_pos_weight),
                feature_set="A+B",
            )
        base_estimators: dict[str, Any] = {"C": models["C"].estimator}
        if "F" not in models:
            from catboost import CatBoostClassifier

            adapter = CatBoostFeatureAdapter(n_components=20)
            adapter.fit(feature_pack)
            X_f = adapter.transform(feature_pack)
            y_arr = np.asarray(y)
            cat_features = adapter.cat_feature_indices
            cat_final = CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=42,
                verbose=False,
                auto_class_weights=None if catboost_class_weights is not None else "Balanced",
                class_weights=catboost_class_weights,
            )
            cat_final.fit(X_f, y_arr, cat_features=cat_features)
            models["F"] = TrainedModel(
                model_id="F",
                estimator=_WrappedAdapterEstimator((adapter, cat_final)),
                feature_set="PACK",
            )
        if "H" not in models:
            models["H"] = TrainedModel(
                model_id="H",
                estimator=TwoStageClassifier(target_recall=0.98, scale_pos_weight=scale_pos_weight).fit(feature_pack, y),
                feature_set="PACK",
            )
        base_estimators["F"] = models["F"].estimator
        base_estimators["H"] = models["H"].estimator

        stack = StackingEnsemble(base_models=base_estimators, meta_class_weight=logistic_class_weight).fit(feature_pack, y)
        models["G"] = TrainedModel(model_id="G", estimator=stack, feature_set="PACK")

    if "RF" in include_set:
        print("[train_model_suite] Training model RF", flush=True)
        models["RF"] = TrainedModel(
            model_id="RF",
            estimator=_fit(
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight=rf_class_weight,
                    n_jobs=_model_n_jobs(),
                ),
                feature_a,
                y,
            ),
            feature_set="A",
        )

    if "LGBM" in include_set:
        print("[train_model_suite] Training model LGBM", flush=True)
        models["LGBM"] = TrainedModel(
            model_id="LGBM",
            estimator=_fit(
                SparseFriendlyLGBMClassifier(
                    n_estimators=100,
                    learning_rate=0.05,
                    random_state=42,
                    n_jobs=_model_n_jobs(),
                    objective="binary",
                    class_weight=lgbm_class_weight,
                ),
                feature_a,
                y,
            ),
            feature_set="A",
        )

    return models


def train_model_suite(
    feature_pack: FeaturePack,
    y,
    *,
    include: tuple[str, ...] | list[str] | set[str] | None = None,
) -> dict[str, TrainedModel]:
    return _train_model_suite_impl(feature_pack, y, include=include, sensitivity_config=None)


def train_model_suite_top5_sensitivity(
    feature_pack: FeaturePack,
    y,
    *,
    include: tuple[str, ...] | list[str] | set[str] | None = None,
) -> dict[str, TrainedModel]:
    return _train_model_suite_impl(
        feature_pack,
        y,
        include=include,
        sensitivity_config=fixed_top5_sensitivity_config(),
    )


class _WrappedAdapterEstimator:
    def __init__(self, adapter_and_model: tuple[Any, Any]) -> None:
        self.adapter, self.model = adapter_and_model

    def predict_proba(self, feature_pack: FeaturePack) -> np.ndarray:
        X = self.adapter.transform(feature_pack)
        proba = np.asarray(self.model.predict_proba(X))
        return proba

    def predict(self, feature_pack: FeaturePack) -> np.ndarray:
        return (self.predict_proba(feature_pack)[:, 1] >= 0.5).astype(int)


def _resolve_pack_estimator(estimator: Any):
    if isinstance(estimator, tuple) and len(estimator) == 2:
        adapter, model = estimator
        return _WrappedAdapterEstimator((adapter, model))
    return estimator


__all__ = [
    "TrainedModel",
    "fixed_top5_sensitivity_config",
    "fit_model_e_with_mining",
    "TwoStageClassifier",
    "StackingEnsemble",
    "train_model_suite",
    "train_model_suite_top5_sensitivity",
]
