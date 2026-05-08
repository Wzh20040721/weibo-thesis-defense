from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "final_thesis" / "figures"
OUT_PROCESS = ROOT / "final_thesis" / "process"

MODELS = {
    "C": ROOT / "experiments" / "results" / "final_model_C" / "20260427_141715",
    "D": ROOT / "experiments" / "results" / "final_model_D" / "20260427_141949",
}


def configure_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def build_threshold_table(model_id: str, result_dir: Path) -> pd.DataFrame:
    y_true = np.load(result_dir / "data" / "y_test.npy")
    y_score = np.load(result_dir / "data" / "y_score.npy")
    rows = []
    for threshold in np.arange(0.10, 0.91, 0.02):
        y_pred = (y_score >= threshold).astype(int)
        rows.append(
            {
                "model": model_id,
                "threshold": round(float(threshold), 2),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "positive_pred_rate": y_pred.mean(),
            }
        )
    return pd.DataFrame(rows)


def plot_threshold_table(df: pd.DataFrame, model_id: str) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=160)
    ax.plot(df["threshold"], df["precision"], label="Precision", linewidth=2.2)
    ax.plot(df["threshold"], df["recall"], label="Recall", linewidth=2.2)
    ax.plot(df["threshold"], df["f1"], label="F1", linewidth=2.2)
    ax.plot(
        df["threshold"],
        df["positive_pred_rate"],
        label="预测为高关注比例",
        linewidth=1.8,
        linestyle="--",
    )
    best = df.loc[df["f1"].idxmax()]
    ax.scatter([best["threshold"]], [best["f1"]], s=56, zorder=5)
    ax.annotate(
        f"F1最优阈值={best['threshold']:.2f}",
        xy=(best["threshold"], best["f1"]),
        xytext=(best["threshold"] + 0.03, min(best["f1"] + 0.07, 0.98)),
        arrowprops={"arrowstyle": "->", "lw": 1.0},
        fontsize=10,
    )
    ax.set_title(f"模型 {model_id} 阈值敏感性分析", fontsize=14)
    ax.set_xlabel("分类阈值")
    ax.set_ylabel("指标值")
    ax.set_xlim(0.10, 0.90)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_FIG / f"model_{model_id}_threshold_sensitivity.png")
    plt.close(fig)


def main() -> None:
    configure_plot_style()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_PROCESS.mkdir(parents=True, exist_ok=True)
    frames = []
    for model_id, result_dir in MODELS.items():
        df = build_threshold_table(model_id, result_dir)
        frames.append(df)
        df.to_csv(OUT_PROCESS / f"model_{model_id}_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
        plot_threshold_table(df, model_id)
    pd.concat(frames, ignore_index=True).to_csv(
        OUT_PROCESS / "ch5_threshold_sensitivity_C_D.csv",
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
