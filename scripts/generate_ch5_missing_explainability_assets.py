from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN_ROOT = ROOT / "experiments" / "results" / "final_model_C"
RUN_DIR = sorted([p for p in RUN_ROOT.iterdir() if p.is_dir()], key=lambda p: p.name)[-1]
OUT_FIG = ROOT / "final_thesis" / "figures"
OUT_PROC = ROOT / "final_thesis" / "process"
THRESHOLD = 0.47

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def _load_test_indices() -> list[int]:
    pred = pd.read_csv(RUN_DIR / "predictions" / "predictions.csv")
    return list(ast.literal_eval(pred.loc[0, "test_indices"]))


def _short_text(text: str, limit: int = 90) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def _feature_label(name: str) -> str:
    return name.replace("tfidf__word__", "tfidf:").replace("topic__", "topic:").replace("text__", "text:").replace("time__", "time:")


def _top_contrib_table(feature_names: list[str], shap_row: np.ndarray, top_n: int = 10) -> pd.DataFrame:
    order = np.argsort(np.abs(shap_row))[::-1][:top_n]
    return pd.DataFrame(
        {
            "feature": [feature_names[i] for i in order],
            "shap_value": [float(shap_row[i]) for i in order],
            "abs_shap": [float(abs(shap_row[i])) for i in order],
            "direction": ["正向推动" if shap_row[i] > 0 else "负向拉低" for i in order],
        }
    )


def _plot_local_bar(case_name: str, contrib: pd.DataFrame, out_path: Path) -> None:
    plot_df = contrib.iloc[::-1].copy()
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in plot_df["shap_value"]]
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    ax.barh([_feature_label(x) for x in plot_df["feature"]], plot_df["shap_value"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("SHAP value")
    ax.set_title(case_name)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_waterfall(
    case_name: str,
    shap_row: np.ndarray,
    data_row: np.ndarray,
    feature_names: list[str],
    base_value: float,
    out_path: Path,
) -> None:
    import shap

    explanation = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=data_row,
        feature_names=feature_names,
    )
    plt.figure(figsize=(8.5, 6.4), dpi=220)
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(case_name.replace("_", " "), fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_PROC.mkdir(parents=True, exist_ok=True)

    import shap  # Imported lazily because startup can be slow.

    model = joblib.load(RUN_DIR / "models" / "model.joblib")
    x_test = sparse.load_npz(RUN_DIR / "data" / "X_test.npz")
    y_test = np.load(RUN_DIR / "data" / "y_test.npy")
    y_score = np.load(RUN_DIR / "data" / "y_score.npy")
    y_pred = (y_score >= THRESHOLD).astype(int)
    feature_names = json.loads((RUN_DIR / "data" / "feature_names.json").read_text(encoding="utf-8"))

    xgb_model = getattr(model, "model", model)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(x_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    base_value = explainer.expected_value
    if isinstance(base_value, (list, tuple, np.ndarray)):
        base_value = np.asarray(base_value).ravel()[-1]
    base_value = float(base_value)

    # Global SHAP distribution plot, equivalent to the old Figure 5.9.
    # SHAP falls back to gray points when a sparse matrix is passed for display
    # values, so the test matrix is densified only for coloring the beeswarm.
    x_test_display = x_test.toarray()
    max_display = 25
    plt.figure(figsize=(11, 8), dpi=220)
    shap.summary_plot(
        shap_values,
        x_test_display,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title("模型 C 的 SHAP 全局分布图", pad=16)
    plt.tight_layout()
    plt.savefig(OUT_FIG / "model_C_shap_summary_beeswarm.png", bbox_inches="tight")
    plt.close()

    # Choose four representative local cases from the test set.
    cases = {
        "TP_high_attention_correct": np.where((y_test == 1) & (y_pred == 1))[0],
        "FN_high_attention_missed": np.where((y_test == 1) & (y_pred == 0))[0],
        "TN_low_attention_correct": np.where((y_test == 0) & (y_pred == 0))[0],
        "FP_low_attention_overpredicted": np.where((y_test == 0) & (y_pred == 1))[0],
    }
    selectors = {
        "TP_high_attention_correct": lambda idx: idx[np.argmax(y_score[idx])],
        "FN_high_attention_missed": lambda idx: idx[np.argmin(y_score[idx])],
        "TN_low_attention_correct": lambda idx: idx[np.argmin(y_score[idx])],
        "FP_low_attention_overpredicted": lambda idx: idx[np.argmax(y_score[idx])],
    }
    raw = pd.read_csv(ROOT / "data" / "clean" / "yellow_v_posts.csv")
    test_indices = _load_test_indices()
    summaries = []
    local_tables = []
    for case_name, idxs in cases.items():
        if len(idxs) == 0:
            continue
        test_pos = int(selectors[case_name](idxs))
        raw_idx = int(test_indices[test_pos])
        contrib = _top_contrib_table(feature_names, shap_values[test_pos], top_n=10)
        contrib.insert(0, "case", case_name)
        contrib.insert(1, "test_position", test_pos)
        contrib.insert(2, "raw_index", raw_idx)
        local_tables.append(contrib)
        data_row = x_test[test_pos].toarray().ravel()
        _plot_waterfall(
            case_name,
            shap_values[test_pos],
            data_row,
            feature_names,
            base_value,
            OUT_FIG / f"model_C_local_{case_name}.png",
        )
        row = raw.iloc[raw_idx]
        summaries.append(
            {
                "case": case_name,
                "test_position": test_pos,
                "raw_index": raw_idx,
                "true_label": int(y_test[test_pos]),
                "pred_label": int(y_pred[test_pos]),
                "pred_probability": float(y_score[test_pos]),
                "comment_num": row.get("comment_num"),
                "star_num": row.get("star_num"),
                "retweet_num": row.get("retweet_num"),
                "content_preview": _short_text(row.get("content_all", "")),
                "figure": f"figures/model_C_local_{case_name}.png",
            }
        )

    pd.DataFrame(summaries).to_csv(OUT_PROC / "model_C_local_explanation_cases.csv", index=False, encoding="utf-8-sig")
    if local_tables:
        pd.concat(local_tables, ignore_index=True).to_csv(
            OUT_PROC / "model_C_local_explanation_top_contributions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("Generated SHAP global and local explanation assets.")


if __name__ == "__main__":
    main()
