from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        # SHAP waterfall uses the Unicode minus sign (U+2212). Some CJK fonts (e.g. SimHei)
        # don't include that glyph, which makes negative signs disappear and can visually
        # flip the interpretation of blue arrows. Prefer a font that supports both CJK and U+2212.
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from xgboost import DMatrix

if __package__ in {None, ""}:
    # Ensure local package imports (needed for joblib pickle restore).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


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


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_feature_names(path: Path) -> list[str]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return list(json.load(handle))


def _dense_row(X: Any, row_id: int) -> np.ndarray:
    row_values = X[row_id]
    if sparse.issparse(row_values):
        return row_values.toarray().ravel()
    return np.asarray(row_values).ravel()


def _build_test_mapping(*, raw_csv: Path, test_indices: list[int]) -> pd.DataFrame:
    raw = pd.read_csv(raw_csv)
    test_df = raw.iloc[np.asarray(test_indices, dtype=int)].copy()
    test_df = test_df.reset_index(drop=False).rename(columns={"index": "_full_index"})
    test_df["_row_id"] = np.arange(len(test_df), dtype=int)
    return test_df


def _select_targets(
    *,
    fp_csv: Path,
    fn_csv: Path,
    fp_interaction_total_eq: int,
    fn_interaction_total_gt: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fp = pd.read_csv(fp_csv)
    fn = pd.read_csv(fn_csv)

    fp_sel = fp.loc[fp["interaction_total"] == fp_interaction_total_eq].copy()
    fn_sel = fn.loc[fn["interaction_total"] > fn_interaction_total_gt].copy()
    return fp_sel, fn_sel


def _merge_row_ids(*, selected: pd.DataFrame, test_map: pd.DataFrame) -> pd.DataFrame:
    if "mblogid" not in selected.columns or "mblogid" not in test_map.columns:
        raise ValueError("Both selected CSV and test mapping must include 'mblogid'.")

    merged = selected.merge(
        test_map[["mblogid", "_row_id", "_full_index", "weibo_href"]],
        how="left",
        on="mblogid",
        suffixes=("", "_map"),
    )
    merged["_row_id"] = pd.to_numeric(merged["_row_id"], errors="coerce").astype("Int64")
    missing = merged["_row_id"].isna().sum()
    if missing:
        _log(f"Warning: {missing} rows could not be mapped to test-set row ids (will be skipped).")
    merged = merged.loc[merged["_row_id"].notna()].copy()
    merged["_row_id"] = merged["_row_id"].astype(int)

    # If duplicates exist, keep the first occurrence.
    merged = merged.drop_duplicates(subset=["mblogid"], keep="first")
    return merged


def _compute_contribs_for_rows(*, model: Any, X_test: Any, row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model_core = _unwrap_prediction_wrapper(model)

    # Support several shapes:
    # - xgboost.XGBClassifier: has .get_booster()
    # - our weibo_thesis.models.model_factory.XGBoostWrapper: stores sklearn model in .model
    booster = None
    if hasattr(model_core, "get_booster"):
        booster = model_core.get_booster()
    elif hasattr(model_core, "model") and hasattr(model_core.model, "get_booster"):
        booster = model_core.model.get_booster()
    else:
        booster = model_core

    contribs = np.asarray(
        booster.predict(DMatrix(X_test[row_ids]), pred_contribs=True, validate_features=False),
        dtype=float,
    )
    shap_values = contribs[:, :-1]
    base_values = contribs[:, -1]
    return shap_values, base_values


def _save_waterfall(
    *,
    output_path: Path,
    shap_values: np.ndarray,
    base_value: float,
    dense_values: np.ndarray,
    feature_names: list[str],
    title: str,
) -> None:
    explanation = shap.Explanation(
        values=shap_values,
        base_values=float(base_value),
        data=dense_values,
        feature_names=feature_names,
    )
    plt.figure(figsize=(9.6, 6.4))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=360, bbox_inches="tight")
    plt.close("all")


def _group_waterfall_features(
    *,
    feature_names: list[str],
    shap_values: np.ndarray,
    data_values: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Aggregate high-dimensional feature families for cleaner local waterfall plots.

    Requested grouping:
    - TF-IDF -> one group
    - Topic -> one group
    - Time -> one group
    - Sentiment -> one group (if present)
    - Keep low-dimensional text/stat features as-is (e.g. text__*).
    """

    feature_names_arr = np.asarray(feature_names, dtype=object)
    shap_values = np.asarray(shap_values, dtype=float)
    data_values = np.asarray(data_values, dtype=float)

    groups: list[tuple[str, tuple[str, ...]]] = [
        ("TF-IDF(词项整体)", ("tfidf__",)),
        ("Topic(主题整体)", ("topic__",)),
        ("Time(时间整体)", ("time__",)),
        ("Sentiment(情绪整体)", ("sentiment__",)),
    ]

    used = np.zeros(len(feature_names_arr), dtype=bool)
    new_names: list[str] = []
    new_shap: list[float] = []
    new_data: list[float] = []

    def add_group(name: str, mask: np.ndarray) -> None:
        if not mask.any():
            return
        used[mask] = True
        new_names.append(name)
        new_shap.append(float(shap_values[mask].sum()))
        # Aggregated "value" is not meaningful; keep 0 to avoid NaNs in plotting.
        new_data.append(0.0)

    for group_name, prefixes in groups:
        mask = np.zeros(len(feature_names_arr), dtype=bool)
        for pfx in prefixes:
            mask |= np.char.startswith(feature_names_arr.astype(str), pfx)
        add_group(group_name, mask)

    # Keep everything else as individual features (this includes text__* aka stat-like features).
    remaining = ~used
    for name, sv, dv in zip(feature_names_arr[remaining], shap_values[remaining], data_values[remaining], strict=True):
        new_names.append(str(name))
        new_shap.append(float(sv))
        new_data.append(float(dv))

    return new_names, np.asarray(new_shap, dtype=float), np.asarray(new_data, dtype=float)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Generate bulk local SHAP waterfall plots for error samples.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("experiments/results/final_model_C/20260427_141715"),
        help="Experiment run directory containing models/ and data/ (default: final_model_C/20260427_141715).",
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=Path("data/clean/yellow_v_posts.csv"),
        help="Raw weibo CSV used by the experiment (default: data/clean/yellow_v_posts.csv).",
    )
    parser.add_argument(
        "--fp-csv",
        type=Path,
        default=Path("thesis/generated/_fp_candidates_full.csv"),
        help="FP candidates csv (default: thesis/generated/_fp_candidates_full.csv).",
    )
    parser.add_argument(
        "--fn-csv",
        type=Path,
        default=Path("thesis/generated/_fn_candidates_full.csv"),
        help="FN candidates csv (default: thesis/generated/_fn_candidates_full.csv).",
    )
    parser.add_argument(
        "--fp-interaction-total-eq",
        type=int,
        default=0,
        help="Select FP rows where interaction_total equals this value (default: 0).",
    )
    parser.add_argument(
        "--fn-interaction-total-gt",
        type=int,
        default=300,
        help="Select FN rows where interaction_total is greater than this value (default: 300).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("final_thesis/figures/local_shap_errors"),
        help="Output base directory (default: final_thesis/figures/local_shap_errors).",
    )
    parser.add_argument(
        "--max-display",
        type=int,
        default=12,
        help="Max features to display in waterfall (default: 12).",
    )
    parser.add_argument(
        "--group-features",
        action="store_true",
        help="Aggregate TF-IDF / Topic / Time / Sentiment into 1 group each; keep text__ features separate.",
    )
    parser.add_argument(
        "--extra-mblogids",
        type=str,
        default="",
        help="Comma-separated mblogid list to generate additional plots (e.g. TP/TN examples from the paper).",
    )
    parser.add_argument(
        "--extra-subdir",
        type=str,
        default="correct_samples",
        help="Subdirectory under out-dir for --extra-mblogids outputs (default: correct_samples).",
    )
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    model_path = run_dir / "models/model.joblib"
    x_test_path = run_dir / "data/X_test.npz"
    y_score_path = run_dir / "data/y_score.npy"
    feature_names_path = run_dir / "data/feature_names.json"
    test_indices_path = run_dir / "predictions/predictions.csv"

    for p in [model_path, x_test_path, y_score_path, feature_names_path, test_indices_path, args.raw_csv, args.fp_csv, args.fn_csv]:
        if not p.exists():
            raise FileNotFoundError(str(p))

    _log(f"Loading model: {model_path}")
    import joblib

    model = joblib.load(model_path)

    _log(f"Loading X_test: {x_test_path}")
    from scipy.sparse import load_npz

    X_test = load_npz(x_test_path)
    y_score = np.load(y_score_path)
    y_test = np.load(run_dir / "data/y_test.npy").astype(int)
    feature_names = _load_feature_names(feature_names_path)

    _log(f"Loading test indices from: {test_indices_path}")
    test_indices_raw = pd.read_csv(test_indices_path)["test_indices"].iloc[0]
    test_indices = list(ast.literal_eval(test_indices_raw))
    test_map = _build_test_mapping(raw_csv=args.raw_csv, test_indices=test_indices)

    fp_sel, fn_sel = _select_targets(
        fp_csv=args.fp_csv,
        fn_csv=args.fn_csv,
        fp_interaction_total_eq=args.fp_interaction_total_eq,
        fn_interaction_total_gt=args.fn_interaction_total_gt,
    )

    fp_targets = _merge_row_ids(selected=fp_sel, test_map=test_map)
    fn_targets = _merge_row_ids(selected=fn_sel, test_map=test_map)

    out_base = _ensure_dir(args.out_dir)
    fp_out = _ensure_dir(out_base / f"FP_interaction_eq_{args.fp_interaction_total_eq}")
    fn_out = _ensure_dir(out_base / f"FN_interaction_gt_{args.fn_interaction_total_gt}")
    extra_out = _ensure_dir(out_base / args.extra_subdir) if args.extra_mblogids.strip() else None

    _log(f"FP targets: {len(fp_targets)} -> {fp_out}")
    _log(f"FN targets: {len(fn_targets)} -> {fn_out}")
    if extra_out is not None:
        _log(f"Extra mblogids -> {extra_out}")

    # Batch compute SHAP contributions for each group (faster than per-row calls).
    for label, targets, out_dir in [("FP", fp_targets, fp_out), ("FN", fn_targets, fn_out)]:
        if targets.empty:
            continue
        row_ids = targets["_row_id"].astype(int).to_numpy()
        shap_values, base_values = _compute_contribs_for_rows(model=model, X_test=X_test, row_ids=row_ids)

        # y_score aligns with the test-set order.
        probs = y_score[row_ids]
        _log(f"Generating {label} plots: {len(row_ids)}")

        for i in range(len(row_ids)):
            row_id = int(row_ids[i])
            mblogid = str(targets.iloc[i]["mblogid"])
            output_path = out_dir / f"{mblogid}.png"
            dense = _dense_row(X_test, row_id)
            interaction_total = int(targets.iloc[i].get("interaction_total", 0) or 0)
            title = f"{label} | mblogid={mblogid} | p={float(probs[i]):.4f} | interaction_total={interaction_total}"

            local_feature_names = feature_names
            local_values = shap_values[i]
            local_data = dense
            if args.group_features:
                local_feature_names, local_values, local_data = _group_waterfall_features(
                    feature_names=feature_names,
                    shap_values=local_values,
                    data_values=local_data,
                )

            explanation = shap.Explanation(
                values=local_values,
                base_values=float(base_values[i]),
                data=local_data,
                feature_names=local_feature_names,
            )
            plt.figure(figsize=(9.6, 6.4))
            shap.plots.waterfall(explanation, max_display=int(args.max_display), show=False)
            plt.title(title)
            plt.tight_layout()
            plt.savefig(output_path, dpi=360, bbox_inches="tight")
            plt.close("all")

            if (i + 1) % 25 == 0:
                _log(f"{label}: {i+1}/{len(row_ids)} saved...")

    if extra_out is not None:
        wanted = [x.strip() for x in args.extra_mblogids.split(",") if x.strip()]
        if wanted:
            extra_df = pd.DataFrame({"mblogid": wanted})
            extra_targets = _merge_row_ids(selected=extra_df, test_map=test_map)
            _log(f"Generating extra plots: {len(extra_targets)}/{len(wanted)} mapped")
            if not extra_targets.empty:
                row_ids = extra_targets["_row_id"].astype(int).to_numpy()
                shap_values, base_values = _compute_contribs_for_rows(model=model, X_test=X_test, row_ids=row_ids)
                probs = y_score[row_ids]
                preds = (probs >= 0.47).astype(int)
                truths = y_test[row_ids]

                for i in range(len(row_ids)):
                    row_id = int(row_ids[i])
                    mblogid = str(extra_targets.iloc[i]["mblogid"])
                    output_path = extra_out / f"{mblogid}.png"
                    dense = _dense_row(X_test, row_id)

                    local_feature_names = feature_names
                    local_values = shap_values[i]
                    local_data = dense
                    if args.group_features:
                        local_feature_names, local_values, local_data = _group_waterfall_features(
                            feature_names=feature_names,
                            shap_values=local_values,
                            data_values=local_data,
                        )

                    # Title focuses on prediction/label; engagement columns can be looked up from the CSV if needed.
                    title = (
                        f"EXTRA | mblogid={mblogid} | y_true={int(truths[i])} | y_pred={int(preds[i])} | p={float(probs[i]):.4f}"
                    )

                    explanation = shap.Explanation(
                        values=local_values,
                        base_values=float(base_values[i]),
                        data=local_data,
                        feature_names=local_feature_names,
                    )
                    plt.figure(figsize=(9.6, 6.4))
                    shap.plots.waterfall(explanation, max_display=int(args.max_display), show=False)
                    plt.title(title)
                    plt.tight_layout()
                    plt.savefig(output_path, dpi=360, bbox_inches="tight")
                    plt.close("all")

    _log("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
