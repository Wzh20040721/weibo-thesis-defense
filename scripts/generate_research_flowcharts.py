from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "final_thesis" / "figures" / "generated_flowcharts"

BLUE = "#1f4e79"
BLUE_DARK = "#17365d"
BLUE_LIGHT = "#eaf3fb"
BLUE_MID = "#cfe2f3"
GRAY = "#f5f7fa"
GRAY_LINE = "#7f8c8d"
GREEN_LIGHT = "#eaf6ef"
ORANGE_LIGHT = "#fff3df"


plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def wrap_text(text: str, width: int = 14) -> str:
    lines: list[str] = []
    for part in str(text).split("\n"):
        if len(part) <= width:
            lines.append(part)
        else:
            lines.extend(textwrap.wrap(part, width=width, break_long_words=False, replace_whitespace=False))
    return "\n".join(lines)


def setup_fig(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def box(
    ax,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    *,
    fc: str = BLUE_LIGHT,
    ec: str = BLUE,
    lw: float = 1.5,
    fs: float = 10.5,
    weight: str = "normal",
    radius: float = 0.015,
    wrap: int = 12,
):
    x, y = xy
    w, h = wh
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        wrap_text(text, wrap),
        ha="center",
        va="center",
        fontsize=fs,
        color="#1a1a1a",
        fontweight=weight,
        linespacing=1.25,
    )
    return patch


def label(ax, x: float, y: float, text: str, *, fs: float = 9, color: str = BLUE_DARK, ha: str = "center"):
    ax.text(x, y, wrap_text(text, 18), ha=ha, va="center", fontsize=fs, color=color, linespacing=1.2)


def arrow(ax, start: tuple[float, float], end: tuple[float, float], *, color: str = BLUE, lw: float = 1.5, rad: float = 0):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            lw=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
            connectionstyle=f"arc3,rad={rad}",
            mutation_scale=11,
        ),
    )


def dashed_group(ax, xy: tuple[float, float], wh: tuple[float, float], title: str):
    x, y = xy
    w, h = wh
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.1,
        edgecolor=GRAY_LINE,
        facecolor="none",
        linestyle=(0, (4, 4)),
    )
    ax.add_patch(rect)
    ax.text(x + 0.018, y + h - 0.025, title, ha="left", va="center", fontsize=10, color=BLUE_DARK, fontweight="bold")


def save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def figure_1_roadmap():
    fig, ax = setup_fig(13.5, 7.2)
    main = [
        ("原始微博数据", 0.06),
        ("AI 话题\n帖子筛选", 0.18),
        ("黄 V 个人\n认证样本", 0.30),
        ("数据清洗\n字段整理", 0.42),
        ("关注度\n标签构建", 0.54),
        ("文本内容\n特征工程", 0.66),
        ("A-F 递进\n模型实验", 0.78),
        ("模型解释\n消融分析", 0.90),
    ]
    y = 0.62
    w, h = 0.095, 0.12
    for i, (t, x) in enumerate(main):
        box(ax, (x - w / 2, y), (w, h), t, fc=BLUE_LIGHT, fs=10, weight="bold", wrap=7)
        if i:
            prev_x = main[i - 1][1]
            arrow(ax, (prev_x + w / 2, y + h / 2), (x - w / 2, y + h / 2))
    box(ax, (0.31, 0.28), (0.21, 0.14), "评论数 / 点赞数 / 转发数\n→ 熵权综合热度得分\n→ 高关注 / 低关注", fc=GREEN_LIGHT, fs=9, wrap=18)
    arrow(ax, (0.54, y), (0.43, 0.42), rad=-0.12)
    feature_nodes = [
        ("TF-IDF\n词项特征", 0.57),
        ("LDA-Topic\n主题特征", 0.66),
        ("Stat\n结构化文本", 0.75),
        ("Time\n发布时间", 0.84),
        ("Sentiment\n情感特征", 0.93),
    ]
    for t, x in feature_nodes:
        box(ax, (x - 0.037, 0.31), (0.074, 0.095), t, fc=GRAY, ec=BLUE, fs=7.9, wrap=8)
        arrow(ax, (0.66, y), (x, 0.405), rad=0.08)
    box(ax, (0.86, 0.12), (0.13, 0.10), "研究结论", fc=BLUE_MID, fs=11, weight="bold")
    arrow(ax, (0.90, y), (0.92, 0.22), rad=-0.12)
    label(ax, 0.19, 0.23, "最终样本：约 19640 条黄 V 微博帖子\n年份范围：2013-2025；高关注比例约 50%", fs=9.5)
    ax.text(0.5, 0.92, "论文总技术路线图", ha="center", va="center", fontsize=16, color=BLUE_DARK, fontweight="bold")
    save(fig, "fig_01_technology_roadmap")


def figure_2_sample_label():
    fig, ax = setup_fig(12.5, 8.0)
    dashed_group(ax, (0.04, 0.18), (0.40, 0.68), "样本筛选")
    dashed_group(ax, (0.54, 0.18), (0.40, 0.68), "标签生成")
    left = [
        ("原始 AI 话题\n微博数据", 0.71),
        ("数据清洗", 0.61),
        ("保留关键字段\n正文/时间/互动/认证", 0.51),
        ("AI 话题相关\n帖子筛选", 0.41),
        ("用户发帖数 > 50", 0.31),
        ("黄 V 个人认证\n用户筛选", 0.21),
    ]
    for i, (t, y) in enumerate(left):
        box(ax, (0.13, y), (0.22, 0.065), t, fs=9.5, wrap=13)
        if i:
            arrow(ax, (0.24, left[i - 1][1]), (0.24, y + 0.065))
    box(ax, (0.19, 0.07), (0.27, 0.075), "最终分析样本\n19640 条帖子 / 183 个用户 / 2013-2025", fc=GREEN_LIGHT, fs=9, wrap=20)
    arrow(ax, (0.31, 0.21), (0.32, 0.145))

    right = [
        ("评论数", 0.61, 0.55),
        ("点赞数", 0.72, 0.55),
        ("转发数", 0.83, 0.55),
    ]
    for t, x, y in right:
        box(ax, (x - 0.04, y), (0.08, 0.06), t, fs=9.5)
        arrow(ax, (x, y), (0.72, 0.48), rad=0.05)
    box(ax, (0.62, 0.44), (0.20, 0.07), "归一化 / 标准化处理", fs=9.5, wrap=15)
    box(ax, (0.62, 0.34), (0.20, 0.07), "熵权法计算权重", fs=9.5)
    box(ax, (0.62, 0.24), (0.20, 0.07), "熵权综合热度得分", fc=GREEN_LIGHT, fs=9.5, wrap=12)
    for y1, y2 in [(0.44, 0.41), (0.34, 0.31)]:
        arrow(ax, (0.72, y1), (0.72, y2))
    arrow(ax, (0.46, 0.105), (0.62, 0.275), rad=-0.18)
    diamond = patches.RegularPolygon((0.72, 0.16), numVertices=4, radius=0.07, orientation=0.785, facecolor=ORANGE_LIGHT, edgecolor=BLUE, linewidth=1.5)
    ax.add_patch(diamond)
    ax.text(0.72, 0.16, "是否位于\n前 50%", ha="center", va="center", fontsize=9.5, color="#1a1a1a")
    arrow(ax, (0.72, 0.24), (0.72, 0.22))
    box(ax, (0.56, 0.05), (0.13, 0.06), "低关注标签", fc=GRAY, fs=9.5)
    box(ax, (0.75, 0.05), (0.13, 0.06), "高关注标签", fc=BLUE_MID, fs=9.5, weight="bold")
    arrow(ax, (0.67, 0.11), (0.625, 0.11), rad=0.1)
    arrow(ax, (0.77, 0.11), (0.815, 0.11), rad=-0.1)
    ax.text(0.5, 0.93, "样本筛选与关注度标签构建流程图", ha="center", va="center", fontsize=16, color=BLUE_DARK, fontweight="bold")
    save(fig, "fig_02_sample_filtering_labeling")


def figure_3_features():
    fig, ax = setup_fig(13.0, 7.5)
    box(ax, (0.04, 0.44), (0.15, 0.11), "微博帖子正文\n与基础字段", fc=BLUE_MID, fs=10.5, weight="bold", wrap=10)
    box(ax, (0.24, 0.44), (0.15, 0.11), "文本预处理\n去噪/分词/停用词\n字段格式整理", fs=9.5, wrap=12)
    arrow(ax, (0.19, 0.495), (0.24, 0.495))
    branches = [
        ("TF-IDF 词项特征\n最多 5000 词项\n1-2 gram", 0.48, 0.75, BLUE_LIGHT),
        ("LDA-Topic 主题特征\n15 个主题概率\n主导主题/分布熵", 0.48, 0.59, BLUE_LIGHT),
        ("Stat 结构化文本特征\n文本长度/标点/话题/@\nAI 术语等 16 项", 0.48, 0.43, BLUE_LIGHT),
        ("Time 发布时间特征\ndayofweek/is_am\nis_weekend/is_holiday", 0.48, 0.27, BLUE_LIGHT),
        ("Sentiment 情感特征\nscore/daily index\nmonthly mean", 0.48, 0.11, BLUE_LIGHT),
    ]
    for t, x, y, fc in branches:
        box(ax, (x, y), (0.24, 0.10), t, fc=fc, fs=9.2, wrap=17)
        arrow(ax, (0.39, 0.495), (x, y + 0.05), rad=0.07 if y > 0.43 else -0.07)
    box(ax, (0.78, 0.42), (0.13, 0.12), "特征拼接\n特征组合", fc=GREEN_LIGHT, fs=10.5, weight="bold")
    for _, x, y, _ in branches:
        arrow(ax, (x + 0.24, y + 0.05), (0.78, 0.48), rad=0.08 if y > 0.42 else -0.08)
    box(ax, (0.84, 0.22), (0.13, 0.10), "模型输入矩阵 X", fc=BLUE_MID, fs=10.5, weight="bold")
    arrow(ax, (0.845, 0.42), (0.89, 0.32))
    box(ax, (0.84, 0.08), (0.13, 0.08), "目标变量 y\n高关注 / 低关注", fc=ORANGE_LIGHT, fs=9.5, wrap=12)
    arrow(ax, (0.905, 0.22), (0.905, 0.16))
    ax.text(0.5, 0.94, "文本内容特征工程总流程图", ha="center", va="center", fontsize=16, color=BLUE_DARK, fontweight="bold")
    save(fig, "fig_03_feature_engineering")


def figure_4_models():
    fig, ax = setup_fig(14.0, 6.8)
    models = [
        ("模型 A\nTF-IDF + Time\nLogistic Regression", 0.05),
        ("模型 B\nA + LDA-Topic\nXGBoost", 0.20),
        ("模型 C\nB + Stat\nXGBoost", 0.35),
        ("模型 D\nC + Sentiment\nXGBoost", 0.50),
        ("模型 E\nC + Hard Negative Mining\nXGBoost", 0.65),
        ("模型 F\nC + Two-Stage XGBoost\nF1≈0.764 / Recall≈0.876", 0.80),
    ]
    y, w, h = 0.56, 0.13, 0.16
    for i, (t, x) in enumerate(models):
        fc = BLUE_LIGHT if i < 2 else GREEN_LIGHT if i < 4 else ORANGE_LIGHT
        box(ax, (x, y), (w, h), t, fc=fc, fs=8.8, weight="bold", wrap=18)
        if i:
            arrow(ax, (models[i - 1][1] + w, y + h / 2), (x, y + h / 2))
    box(ax, (0.18, 0.27), (0.28, 0.12), "统一训练/测试划分\ntest_size=0.2，random_state=42\nstratify=true", fc=GRAY, ec=GRAY_LINE, fs=9.5, wrap=24)
    box(ax, (0.56, 0.25), (0.34, 0.15), "统一评价指标\nPrecision / Recall / F1 / ROC-AUC / PR-AUC\nTop5% Precision / Top10% Precision", fc=BLUE_MID, fs=9.5, weight="bold", wrap=28)
    ax.plot([0.115, 0.865], [0.49, 0.49], color=BLUE, linewidth=1.5)
    for _, x in models:
        arrow(ax, (x + w / 2, y), (x + w / 2, 0.49), lw=1.2)
    arrow(ax, (0.49, 0.49), (0.68, 0.40), rad=-0.08)
    arrow(ax, (0.46, 0.33), (0.56, 0.33))
    box(ax, (0.38, 0.08), (0.30, 0.08), "输出：A-F 模型性能对比与递进贡献判断", fc=GREEN_LIGHT, fs=10, weight="bold", wrap=22)
    arrow(ax, (0.73, 0.25), (0.56, 0.16), rad=-0.08)
    ax.text(0.5, 0.91, "A-F 模型递进实验流程图", ha="center", va="center", fontsize=16, color=BLUE_DARK, fontweight="bold")
    save(fig, "fig_04_model_progression")


def figure_5_explain_ablation():
    fig, ax = setup_fig(13.5, 7.6)
    box(ax, (0.05, 0.48), (0.22, 0.14), "主解释模型：模型 C\nXGBoost，B + Stat\nTF-IDF / LDA / Stat / Time", fc=BLUE_MID, fs=10, weight="bold", wrap=20)
    box(ax, (0.05, 0.27), (0.22, 0.10), "对比预测模型：模型 F\nTwo-Stage XGBoost", fc=GRAY, ec=GRAY_LINE, fs=9.5, wrap=18)
    paths = [
        ("SHAP 全局解释", "计算全局 SHAP 值\n→ 识别重要特征组\n→ 解释总体影响方向", 0.39, 0.68, GREEN_LIGHT),
        ("局部样本解释", "选择典型样本\n→ TP / TN / FP / FN\n→ 单条微博判别逻辑", 0.39, 0.43, BLUE_LIGHT),
        ("特征组消融分析", "移除单一特征组\n→ 重新评估\n→ 比较 F1 / ROC-AUC / PR-AUC", 0.39, 0.18, ORANGE_LIGHT),
    ]
    for title, body, x, y, fc in paths:
        box(ax, (x, y), (0.23, 0.14), f"{title}\n{body}", fc=fc, fs=9.2, weight="bold", wrap=20)
        arrow(ax, (0.27, 0.55), (x, y + 0.07), rad=0.06 if y > 0.43 else -0.06)
    box(ax, (0.70, 0.68), (0.20, 0.10), "重要特征组\nTF-IDF / LDA-Topic\n结构化文本 / 时间", fc=GREEN_LIGHT, fs=9.5, wrap=16)
    box(ax, (0.70, 0.43), (0.20, 0.10), "典型样本类型\n高关注正确识别\n低关注误判/漏判", fc=BLUE_LIGHT, fs=9.5, wrap=16)
    box(ax, (0.70, 0.18), (0.20, 0.10), "特征组边际贡献\nTF-IDF / LDA / Stat\nTime / Sentiment", fc=ORANGE_LIGHT, fs=9.5, wrap=17)
    for y in [0.75, 0.50, 0.25]:
        arrow(ax, (0.62, y), (0.70, y - 0.03))
    box(ax, (0.71, 0.03), (0.25, 0.09), "形成高关注预测机制解释\n主题语义、文本结构、发布时间与情绪因素", fc=BLUE_MID, fs=9.3, weight="bold", wrap=24)
    ax.plot([0.94, 0.94], [0.23, 0.62], color=BLUE, linewidth=1.4)
    for x, y in [(0.90, 0.73), (0.90, 0.48), (0.90, 0.23)]:
        arrow(ax, (x, y), (0.94, min(max(y, 0.23), 0.62)), rad=0)
    arrow(ax, (0.94, 0.23), (0.88, 0.12), rad=-0.08)
    ax.text(0.5, 0.94, "模型解释与消融分析框架图", ha="center", va="center", fontsize=16, color=BLUE_DARK, fontweight="bold")
    save(fig, "fig_05_explainability_ablation")


def main():
    figure_1_roadmap()
    figure_2_sample_label()
    figure_3_features()
    figure_4_models()
    figure_5_explain_ablation()
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
