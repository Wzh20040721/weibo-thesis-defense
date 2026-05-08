from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "final_thesis" / "figures"
OUT_PROC = ROOT / "final_thesis" / "process"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_PROC.mkdir(parents=True, exist_ok=True)

    rows = [
        ("A", "TF-IDF + Time", "基础文本与时间", 0.7439, 0.8138, 0.7963),
        ("B", "A + LDA-Topic", "加入主题特征", 0.7503, 0.8156, 0.8003),
        ("C", "B + Stat", "加入结构化文本特征", 0.7587, 0.8252, 0.8093),
        ("D", "C + Sentiment", "加入情绪特征", 0.7525, 0.8261, 0.8098),
    ]
    df = pd.DataFrame(rows, columns=["model", "features", "ablation_step", "F1", "ROC-AUC", "PR-AUC"])
    for col in ["F1", "ROC-AUC", "PR-AUC"]:
        df[f"delta_{col}_vs_previous"] = df[col].diff()
        df.loc[0, f"delta_{col}_vs_previous"] = 0.0
    df.to_csv(OUT_PROC / "ch5_feature_group_ablation.csv", index=False, encoding="utf-8-sig")

    delta = df[["model", "ablation_step", "delta_F1_vs_previous", "delta_ROC-AUC_vs_previous", "delta_PR-AUC_vs_previous"]]
    delta.to_csv(OUT_PROC / "ch5_feature_group_ablation_delta.csv", index=False, encoding="utf-8-sig")

    for metric in ["F1", "ROC-AUC", "PR-AUC"]:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=220)
        ax.plot(df["model"], df[metric], marker="o", linewidth=2, color="#4C72B0")
        for x, y in zip(df["model"], df[metric]):
            ax.text(x, y + 0.001, f"{y:.4f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"特征组递进消融：{metric}")
        ax.set_xlabel("模型")
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.25)
        pad = 0.01 if metric == "F1" else 0.006
        ax.set_ylim(df[metric].min() - pad, df[metric].max() + pad)
        fig.tight_layout()
        fig.savefig(OUT_FIG / f"ch5_ablation_{metric.lower().replace('-', '_')}.png", bbox_inches="tight")
        plt.close(fig)

    print("Generated chapter 5 ablation assets.")


if __name__ == "__main__":
    main()
