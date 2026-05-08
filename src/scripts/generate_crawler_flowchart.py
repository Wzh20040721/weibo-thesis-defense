from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def _box(ax, xy, text, width=2.8, height=0.9):
    rect = Rectangle(xy, width, height, linewidth=1.2, edgecolor="#2b2b2b", facecolor="#f5f5f5")
    ax.add_patch(rect)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=10,
        wrap=True,
    )
    return rect


def _arrow(ax, start, end):
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color="#2b2b2b")
    ax.add_patch(arrow)


def generate_flowchart_png(output_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    b1 = _box(ax, (0.8, 8.6), "关键词\n+日期范围")
    b2 = _box(ax, (4.0, 8.6), "生成检索URL\nscope=ori\nsuball=1\ntimescope=custom")
    b3 = _box(ax, (7.1, 8.6), "高峰时段采样\n10:00-11:00\n18:00-19:00")

    b4 = _box(ax, (0.8, 6.2), "请求准备\n随机UA\nCookie会话\n常规请求头")
    b5 = _box(ax, (4.0, 6.2), "随机延迟\n1-5s / 2-7s\n模拟访问")
    b6 = _box(ax, (7.1, 6.2), "抓取页面\n最多重试3次\n429时长等待")

    b7 = _box(ax, (0.8, 3.8), "JS重定向处理\nlocation.replace\n再次请求")
    b8 = _box(ax, (4.0, 3.8), "解析列表\n提取字段\n过滤缺失内容")
    b9 = _box(ax, (7.1, 3.8), "分页继续\nnext链接\n随机等待")

    b10 = _box(ax, (2.4, 1.4), "时间范围过滤\n保留目标时段")
    b11 = _box(ax, (6.2, 1.4), "写入CSV\n动态字段头")

    _arrow(ax, (2.0, 8.6), (4.0, 8.6))
    _arrow(ax, (6.8, 8.6), (7.1, 8.6))
    _arrow(ax, (2.0, 8.6), (2.0, 7.1))
    _arrow(ax, (5.2, 8.6), (5.2, 7.1))
    _arrow(ax, (8.3, 8.6), (8.3, 7.1))

    _arrow(ax, (2.0, 6.2), (4.0, 6.2))
    _arrow(ax, (6.8, 6.2), (7.1, 6.2))
    _arrow(ax, (2.0, 6.2), (2.0, 4.7))
    _arrow(ax, (5.2, 6.2), (5.2, 4.7))
    _arrow(ax, (8.3, 6.2), (8.3, 4.7))

    _arrow(ax, (2.0, 3.8), (4.0, 3.8))
    _arrow(ax, (6.8, 3.8), (7.1, 3.8))
    _arrow(ax, (5.2, 3.8), (3.6, 2.3))
    _arrow(ax, (8.3, 3.8), (7.0, 2.3))

    _arrow(ax, (4.4, 1.4), (6.2, 1.4))

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    figure_output = project_root / "output" / "analysis" / "figures" / "crawler_flowchart.png"
    thesis_figures = project_root / "论文" / "figures" / "crawler_flowchart.png"

    generate_flowchart_png(figure_output)
    thesis_figures.parent.mkdir(parents=True, exist_ok=True)
    thesis_figures.write_bytes(figure_output.read_bytes())


if __name__ == "__main__":
    main()
