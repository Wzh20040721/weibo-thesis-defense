from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "final_thesis" / "figures" / "svg_flow_diagrams_clean"


CSS = r"""
  <defs>
    <pattern id="paper-dots" width="28" height="28" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="#e8e1d7" opacity="0.38"/>
      <circle cx="16" cy="12" r="0.8" fill="#e8e1d7" opacity="0.22"/>
      <circle cx="10" cy="22" r="0.9" fill="#e8e1d7" opacity="0.18"/>
    </pattern>
    <marker id="arrow-sky" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto">
      <path d="M2 2 L10 6 L2 10" fill="none" stroke="#2f7cf6" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
    <marker id="arrow-mint" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto">
      <path d="M2 2 L10 6 L2 10" fill="none" stroke="#24b36b" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
    <marker id="arrow-amber" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto">
      <path d="M2 2 L10 6 L2 10" fill="none" stroke="#d79210" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
    <marker id="arrow-ink" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto">
      <path d="M2 2 L10 6 L2 10" fill="none" stroke="#2d2926" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
  </defs>
  <style>
    :root { --ink:#2d2926; --muted:#746a61; --paper:#fcfbf7; --sky:#dcebff; --mint:#dff7e8; --sand:#fff0cf; --amber:#ffe8b5; --graphite:#eae6e1; --coral:#ffe0d7; }
    .bg { fill: var(--paper); }
    .title { font-family: "Microsoft YaHei", "SimHei", sans-serif; font-size: 34px; font-weight: 700; fill: var(--ink); }
    .subtitle { font-family: "Microsoft YaHei", "SimHei", sans-serif; font-size: 17px; fill: var(--muted); font-weight: 600; }
    .label { font-family: "Microsoft YaHei", "SimHei", sans-serif; font-size: 20px; font-weight: 700; fill: var(--ink); }
    .caption { font-family: "Microsoft YaHei", "SimHei", sans-serif; font-size: 13px; font-weight: 600; fill: var(--muted); }
    .small { font-family: "Microsoft YaHei", "SimHei", sans-serif; font-size: 14px; fill: var(--muted); font-weight: 600; }
    .group-title { font-family: "Microsoft YaHei", "SimHei", sans-serif; font-size: 18px; fill: #7a6f66; font-weight: 700; }
    .node-main { stroke: var(--ink); stroke-width: 3; rx: 18; ry: 18; }
    .node-echo { stroke: var(--ink); stroke-width: 1.5; fill: none; opacity: .45; rx: 18; ry: 18; transform: translate(3px, -3px); }
    .sky { fill: var(--sky); } .mint { fill: var(--mint); } .sand { fill: var(--sand); } .amber { fill: var(--amber); } .graphite { fill: var(--graphite); } .coral { fill: var(--coral); }
    .group { fill: none; stroke: #ded4c8; stroke-width: 2; stroke-dasharray: 10 12; rx: 22; ry: 22; }
    .flow { fill: none; stroke-width: 4; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 12 10; animation: dash 2.2s linear infinite; }
    .sky-flow { stroke: #2f7cf6; marker-end: url(#arrow-sky); } .mint-flow { stroke: #24b36b; marker-end: url(#arrow-mint); } .amber-flow { stroke: #d79210; marker-end: url(#arrow-amber); } .ink-flow { stroke: #2d2926; marker-end: url(#arrow-ink); }
    .static { fill: none; stroke: #7a6f66; stroke-width: 2.5; stroke-dasharray: 7 8; marker-end: url(#arrow-ink); }
    @keyframes dash { to { stroke-dashoffset: -44; } }
  </style>
"""


def text_lines(x: int, y: int, lines: list[str], cls: str = "label", gap: int = 26, anchor: str = "middle") -> str:
    return "\n".join(
        f'<text x="{x}" y="{y + i * gap}" text-anchor="{anchor}" class="{cls}">{line}</text>'
        for i, line in enumerate(lines)
    )


def node(x: int, y: int, w: int, h: int, label: list[str], caption: list[str] | None = None, tone: str = "sky") -> str:
    cy = y + h // 2
    label_start = cy - (len(label) - 1) * 13 - (12 if caption else 0)
    cap_start = cy + len(label) * 13 + 12
    return f"""
    <g>
      <rect x="{x}" y="{y}" width="{w}" height="{h}" class="node-echo"/>
      <rect x="{x}" y="{y}" width="{w}" height="{h}" class="node-main {tone}"/>
      {text_lines(x + w//2, label_start, label, "label")}
      {text_lines(x + w//2, cap_start, caption or [], "caption", gap=18)}
    </g>
    """


def pill(x: int, y: int, w: int, h: int, label: list[str], caption: list[str] | None = None, tone: str = "sand") -> str:
    cy = y + h // 2
    label_start = cy - (len(label) - 1) * 13 - (12 if caption else 0)
    cap_start = cy + len(label) * 13 + 12
    return f"""
    <g>
      <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h//2}" ry="{h//2}" class="node-echo"/>
      <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h//2}" ry="{h//2}" class="node-main {tone}"/>
      {text_lines(x + w//2, label_start, label, "label")}
      {text_lines(x + w//2, cap_start, caption or [], "caption", gap=18)}
    </g>
    """


def diamond(cx: int, cy: int, w: int, h: int, label: list[str], caption: list[str] | None = None) -> str:
    pts = f"{cx},{cy-h//2} {cx+w//2},{cy} {cx},{cy+h//2} {cx-w//2},{cy}"
    label_start = cy - (len(label) - 1) * 13 - (10 if caption else 0)
    cap_start = cy + len(label) * 13 + 10
    return f"""
    <g>
      <polygon points="{pts}" fill="var(--amber)" stroke="var(--ink)" stroke-width="3"/>
      <polygon points="{pts}" fill="none" stroke="var(--ink)" stroke-width="1.5" opacity=".45" transform="translate(3,-3)"/>
      {text_lines(cx, label_start, label, "label")}
      {text_lines(cx, cap_start, caption or [], "caption", gap=18)}
    </g>
    """


def edge(d: str, tone: str = "sky") -> str:
    return f'<path d="{d}" class="flow {tone}-flow"/>'


def line(x1: int, y1: int, x2: int, y2: int, tone: str = "sky") -> str:
    return edge(f"M{x1},{y1} L{x2},{y2}", tone)


def canvas(width: int, height: int, title: str, subtitle: str, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">
  <title>{title}</title>
  <desc>{subtitle}</desc>
  {CSS}
  <rect width="{width}" height="{height}" class="bg"/>
  <rect width="{width}" height="{height}" fill="url(#paper-dots)" opacity=".75"/>
  <text x="70" y="80" class="title">{title}</text>
  <text x="70" y="112" class="subtitle">{subtitle}</text>
  {body}
</svg>
"""


def fig01() -> str:
    xs = [90, 350, 610, 870, 1130, 1390, 1650]
    y = 225
    body = '<rect x="60" y="170" width="1840" height="185" class="group"/><text x="88" y="205" class="group-title">主研究流程</text>'
    labels = [
        (["原始微博数据"], ["AI 话题相关帖子"], "sky"),
        (["样本筛选"], ["发帖数 > 50；黄 V 认证"], "sky"),
        (["关注度标签构建"], ["评论/点赞/转发 → 熵权热度"], "mint"),
        (["文本内容特征工程"], ["TF-IDF / LDA / Stat / Time / Sentiment"], "sky"),
        (["A-F 递进模型实验"], ["统一训练与评价"], "amber"),
        (["模型解释与消融"], ["SHAP / 局部解释 / 消融"], "mint"),
        (["研究结论"], ["高关注预测机制"], "sand"),
    ]
    for x, (lab, cap, tone) in zip(xs, labels):
        body += node(x, y, 205, 88, lab, cap, tone)
    for i in range(len(xs) - 1):
        body += line(xs[i] + 205, y + 44, xs[i + 1], y + 44, "sky" if i in [0, 1, 3] else "mint" if i in [2, 5] else "amber")
    body += node(360, 500, 245, 92, ["最终样本"], ["19640 条黄 V 微博帖子", "183 个用户；2013-2025"], "graphite")
    body += node(625, 500, 245, 108, ["二分类标签"], ["高关注 / 低关注", "样本比例约 50%"], "mint")
    body += node(890, 500, 245, 108, ["五类特征组"], ["词项、主题、结构", "时间、情绪"], "graphite")
    body += edge("M452,313 C452,395 482,430 482,500", "sky")
    body += edge("M712,313 C712,398 748,430 748,500", "mint")
    body += edge("M972,313 C972,398 1012,430 1012,500", "sky")
    return canvas(1980, 760, "论文总技术路线图", "基于文本内容特征的微博高关注帖子预测研究", body)


def fig02() -> str:
    body = '<rect x="95" y="170" width="560" height="760" class="group"/><text x="125" y="205" class="group-title">样本筛选</text>'
    body += '<rect x="850" y="170" width="650" height="760" class="group"/><text x="880" y="205" class="group-title">标签生成</text>'
    left_x, w, h = 230, 300, 80
    ys = [250, 365, 480, 595, 710]
    left_nodes = [
        (["原始 AI 话题微博数据"], [], "sky"),
        (["数据清洗"], [], "sky"),
        (["保留关键字段"], ["正文、时间、互动、认证、发帖数"], "sky"),
        (["用户发帖数 > 50"], [], "amber"),
        (["黄 V 个人认证筛选"], [], "mint"),
    ]
    for y, (lab, cap, tone) in zip(ys, left_nodes):
        body += node(left_x, y, w, h, lab, cap, tone)
    for y1, y2 in zip(ys, ys[1:]):
        body += line(left_x + w // 2, y1 + h, left_x + w // 2, y2, "sky" if y2 < 595 else "amber")
    body += node(315, 845, 360, 82, ["最终分析样本"], ["19640 条帖子；183 个用户；2013-2025"], "graphite")
    body += line(left_x + w // 2, 790, 495, 845, "mint")
    right_x, rw = 1010, 320
    rys = [250, 365, 480, 595, 710]
    right_nodes = [
        (["三类互动指标"], ["评论数 / 点赞数 / 转发数"], "sky"),
        (["归一化或标准化处理"], [], "sky"),
        (["熵权法计算权重"], [], "mint"),
        (["熵权综合热度得分"], [], "mint"),
        (["是否位于前 50%"], ["中位数阈值"], "diamond"),
    ]
    body += edge("M675,886 C775,886 830,290 1010,290", "sky")
    for y, (lab, cap, tone) in zip(rys[:4], right_nodes[:4]):
        body += node(right_x, y, rw, h, lab, cap, tone)
    body += diamond(right_x + rw // 2, 750, 310, 100, right_nodes[4][0], right_nodes[4][1])
    for y1, y2 in zip(rys[:4], rys[1:4]):
        body += line(right_x + rw // 2, y1 + h, right_x + rw // 2, y2, "mint" if y2 >= 480 else "sky")
    body += line(right_x + rw // 2, 675, right_x + rw // 2, 700, "amber")
    body += pill(925, 870, 245, 74, ["低关注标签"], None, "graphite")
    body += pill(1250, 870, 245, 74, ["高关注标签"], None, "sand")
    body += edge("M1110,795 C1060,840 1030,855 1048,870", "ink")
    body += edge("M1230,795 C1320,835 1370,850 1372,870", "amber")
    return canvas(1620, 1040, "样本筛选与关注度标签构建流程图", "标签由评论数、点赞数、转发数的熵权综合热度得分生成", body)


def fig03() -> str:
    body = node(65, 455, 250, 90, ["微博帖子正文", "与基础字段"], None, "sky")
    body += node(390, 455, 270, 90, ["文本预处理"], ["去噪、分词、停用词处理"], "sky")
    body += line(315, 500, 390, 500, "sky")
    feats = [
        (760, 165, ["TF-IDF 词项特征"], ["最多 5000 词项；1-2 gram"], "sky"),
        (760, 315, ["LDA-Topic 主题特征"], ["15 个主题概率；主导主题；分布熵"], "mint"),
        (760, 465, ["Stat 结构化文本特征"], ["长度、标点、话题、@、AI 术语等 16 项"], "amber"),
        (760, 615, ["Time 发布时间特征"], ["dayofweek / is_am / is_weekend"], "graphite"),
        (760, 735, ["Sentiment 情感特征"], ["sentiment_score / daily / monthly"], "coral"),
    ]
    for x, y, lab, cap, tone in feats:
        body += node(x, y, 340, 88, lab, cap, tone)
        body += edge(f"M660,500 C710,500 710,{y+44} 760,{y+44}", tone if tone != "graphite" else "ink")
    body += node(1250, 455, 250, 90, ["特征拼接与组合"], None, "mint")
    for _, y, _, _, tone in feats:
        body += edge(f"M1100,{y+44} C1185,{y+44} 1185,500 1250,500", tone if tone != "graphite" else "ink")
    body += pill(1620, 390, 260, 84, ["模型输入矩阵 X"], ["进入二分类预测模型"], "sand")
    body += node(1620, 590, 260, 78, ["目标变量 y"], ["高关注 / 低关注"], "graphite")
    body += line(1500, 500, 1620, 432, "mint")
    body += edge("M1750,474 C1750,535 1750,560 1750,590", "amber")
    return canvas(1960, 940, "文本内容特征工程总流程图", "微博帖子文本与基础字段被转化为统一模型输入矩阵", body)


def fig04() -> str:
    xs = [70, 350, 630, 910, 1190, 1510]
    labs = [
        (["模型 A"], ["TF-IDF + Time", "Logistic Regression"], "sky"),
        (["模型 B"], ["A + LDA-Topic", "XGBoost"], "sky"),
        (["模型 C"], ["B + Stat", "XGBoost；主解释模型"], "mint"),
        (["模型 D"], ["C + Sentiment", "XGBoost"], "mint"),
        (["模型 E"], ["C + Hard Negative Mining", "XGBoost"], "amber"),
        (["模型 F"], ["C + Two-Stage XGBoost", "F1≈0.764"], "sand"),
    ]
    body = ""
    for x, (lab, cap, tone) in zip(xs, labs):
        body += node(x, 245, 240 if x < 1190 else 300, 96, lab, cap, tone)
    widths = [240, 240, 240, 240, 300, 300]
    for i in range(5):
        body += line(xs[i] + widths[i], 290, xs[i + 1], 290, "sky" if i < 2 else "mint" if i == 2 else "amber")
    body += node(390, 555, 360, 88, ["统一训练/测试划分"], ["test_size=0.2；random_state=42；stratify=true"], "graphite")
    body += node(910, 555, 440, 92, ["统一评价指标"], ["Precision / Recall / F1 / ROC-AUC / PR-AUC / Top5% / Top10%"], "sky")
    body += pill(960, 765, 340, 78, ["输出结论"], ["A-F 性能对比与递进贡献判断"], "mint")
    body += edge("M185,335 C185,470 900,500 990,555", "sky")
    body += edge("M745,335 C745,455 990,470 1030,555", "mint")
    body += edge("M1660,335 C1660,505 1360,535 1350,585", "amber")
    body += line(750, 599, 910, 599, "ink")
    body += line(1130, 647, 1130, 765, "mint")
    return canvas(1880, 960, "A-F 模型递进实验流程图", "以同一训练/测试划分和统一指标比较特征组与方法的递进贡献", body)


def fig05() -> str:
    body = node(70, 420, 300, 105, ["主解释模型：模型 C"], ["XGBoost；TF-IDF / LDA / Stat / Time"], "sky")
    body += node(70, 660, 300, 82, ["对比预测模型：模型 F"], ["Two-Stage XGBoost"], "graphite")
    rows = [
        (520, 185, ["SHAP 全局解释"], ["计算全局 SHAP 值；识别重要特征组"], ["重要特征组"], ["TF-IDF / LDA-Topic / 结构化文本 / 时间"], "mint"),
        (520, 425, ["局部样本解释"], ["TP / TN / FP / FN；单条微博判别逻辑"], ["典型样本类型"], ["高关注正确识别；低关注误判；高关注漏判"], "sky"),
        (520, 665, ["特征组消融分析"], ["移除单一特征组；重新评估指标变化"], ["特征组边际贡献"], ["比较 F1 / ROC-AUC / PR-AUC 变化"], "amber"),
    ]
    for x, y, lab1, cap1, lab2, cap2, tone in rows:
        body += node(x, y, 330, 92, lab1, cap1, tone)
        body += node(1030, y, 360, 92, lab2, cap2, tone)
        body += edge(f"M370,472 C440,472 445,{y+46} 520,{y+46}", tone if tone != "amber" else "amber")
        body += line(850, y + 46, 1030, y + 46, tone if tone != "amber" else "amber")
    body += pill(1540, 425, 300, 105, ["形成高关注预测机制解释"], ["主题语义、文本结构、发布时间与情绪因素"], "sand")
    for _, y, _, _, _, _, tone in rows:
        body += edge(f"M1390,{y+46} C1480,{y+46} 1480,477 1540,477", tone if tone != "amber" else "amber")
    return canvas(1920, 900, "模型解释与消融分析框架图", "以模型 C 为主解释对象，结合 SHAP、局部样本和特征组消融", body)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = {
        "fig_01_clean_technology_roadmap.svg": fig01(),
        "fig_02_clean_sample_filtering_labeling.svg": fig02(),
        "fig_03_clean_feature_engineering.svg": fig03(),
        "fig_04_clean_model_progression.svg": fig04(),
        "fig_05_clean_explainability_ablation.svg": fig05(),
    }
    for name, svg in figs.items():
        (OUT_DIR / name).write_text(svg, encoding="utf-8")
        print(OUT_DIR / name)


if __name__ == "__main__":
    main()
