from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "experiments" / "results" / "final_model_C"
RUN_DIR = sorted([p for p in RUN_ROOT.iterdir() if p.is_dir()], key=lambda p: p.name)[-1]
SHAP_SUMMARY = RUN_DIR / "data" / "shap_summary.csv"
OUT_FIG = ROOT / "final_thesis" / "figures" / "model_C_feature_importance_without_text.png"
OUT_CSV = ROOT / "final_thesis" / "process" / "model_C_without_text_top_features.csv"


def main() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    summary = pd.read_csv(SHAP_SUMMARY)
    mask = ~summary["feature"].str.startswith("tfidf__") & ~summary["feature"].str.startswith("topic__")
    plot_df = (
        summary.loc[mask]
        .sort_values("mean_abs_shap", ascending=False)
        .head(15)
        .copy()
    )
    plot_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    chart_df = plot_df.sort_values("mean_abs_shap", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(11, 7.2), dpi=220)
    bars = ax.barh(chart_df["feature"], chart_df["mean_abs_shap"], color="#5B8DB8", alpha=0.92)
    max_value = chart_df["mean_abs_shap"].max()
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_value * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            fontsize=9,
        )
    ax.set_title("模型 C 非 TF-IDF 与 LDA-Topic 特征重要性", fontsize=14)
    ax.set_xlabel("Mean |SHAP|")
    ax.set_xlim(0, max_value * 1.18)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
