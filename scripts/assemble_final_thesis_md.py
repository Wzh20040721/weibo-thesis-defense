from pathlib import Path
import re


ROOT = Path.cwd()
FINAL = ROOT / "final_thesis"
DRAFTS = FINAL / "drafts"
PROC = FINAL / "process"
OUT = FINAL / "毕业论文_final.md"


def read(name: str) -> str:
    return (DRAFTS / name).read_text(encoding="utf-8")


def split_explain_and_ch6(text: str) -> tuple[str, str]:
    marker = r"\chapter{结论与展望}"
    if marker not in text:
        return text, ""
    before, after = text.split(marker, 1)
    return before, marker + after


def replace_ch5_interface(ch5: str, explain: str) -> str:
    start = r"\section{模型可解释性分析接口}"
    end = r"\section{情绪特征增强模型 D}"
    if start not in ch5 or end not in ch5:
        return ch5 + "\n\n" + explain
    before, rest = ch5.split(start, 1)
    _, after = rest.split(end, 1)
    explain = explain.replace(r"\chapter{模型可解释性专项分析}", r"\section{模型可解释性分析}")
    return before + explain + "\n\n" + end + after


def basic_tex_to_md(text: str) -> str:
    replacements = [
        (r"\\chapter\{([^{}]+)\}", r"# \1"),
        (r"\\section\{([^{}]+)\}", r"## \1"),
        (r"\\subsection\{([^{}]+)\}", r"### \1"),
        (r"\\subsubsection\{([^{}]+)\}", r"#### \1"),
        (r"\\chapter\*\{([^{}]+)\}", r"# \1"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)

    text = text.replace(r"\begin{abstract}", "").replace(r"\end{abstract}", "")
    text = re.sub(r"\\keywordscn\{([^{}]+)\}", r"**关键词：** \1", text)
    text = re.sub(r"\\keywordsen\{([^{}]+)\}", r"**Keywords:** \1", text)
    text = re.sub(r"\\label\{[^{}]+\}", "", text)
    text = re.sub(r"\\ref\{([^{}]+)\}", r"\1", text)
    text = text.replace(r"\%", "%")
    text = text.replace(r"\_", "_")
    text = text.replace(r"\texttt{", "`").replace("}", "}")
    text = re.sub(r"`([^`{}]+)\}", r"`\1`", text)
    text = text.replace(r"\textbf{", "**")
    text = re.sub(r"\*\*([^{}]+)\}", r"**\1**", text)
    text = text.replace(r"\cite{", "[文献：")
    text = re.sub(r"\[文献：([^{}]+)\}", r"[文献：\1]", text)

    # Convert common figure blocks to Markdown images.
    def fig_repl(match):
        body = match.group(1)
        img = re.search(r"\\includegraphics(?:\[[^\]]+\])?\{([^{}]+)\}", body)
        cap = re.search(r"\\caption\{([^{}]+)\}", body)
        if not img:
            return ""
        path = img.group(1)
        name = Path(path).name
        cap_text = cap.group(1) if cap else name
        # Figures have been copied into final_thesis/figures with normalized names where possible.
        normalized = {
            "ln_dist_by_verified_type.png": "figures/ln_dist_by_verified_type.png",
            "ln_dist_by_follower_tier.png": "figures/ln_dist_by_follower_tier.png",
            "ln_dist_boxplot_comparison.png": "figures/ln_dist_boxplot_comparison.png",
            "yellow_v_ln_distribution.png": "figures/yellow_v_ln_distribution.png",
            "feature_importance.png": "figures/model_C_feature_importance.png",
            "feature_importance_without_text.png": "figures/model_C_feature_importance_without_text.png",
            "feature_importance_only_topic.png": "figures/model_C_feature_importance_only_topic.png",
            "feature_importance_only_tfidf.png": "figures/model_C_feature_importance_only_tfidf.png",
            "feature_importance_with_tfidf_and_topic.png": "figures/model_C_feature_importance_with_tfidf_and_topic.png",
            "roc_curve.png": "figures/model_C_roc_curve.png",
            "pr_curve.png": "figures/model_C_pr_curve.png",
            "confusion_matrix.png": "figures/model_C_confusion_matrix.png",
        }.get(name, f"figures/{name}")
        return f"\n![{cap_text}]({normalized})\n"

    text = re.sub(r"\\begin\{figure\}\[.*?\](.*?)\\end\{figure\}", fig_repl, text, flags=re.S)

    # Keep LaTeX tables as fenced blocks for now; they are still useful process content.
    text = re.sub(
        r"(\\begin\{table\}\[.*?\].*?\\end\{table\})",
        lambda m: "\n```latex\n" + m.group(1).strip() + "\n```\n",
        text,
        flags=re.S,
    )

    # Remove remaining TeX layout commands that are not meaningful in Markdown.
    text = text.replace(r"\centering", "")
    text = text.replace(r"\small", "")
    text = text.replace(r"\toprule", "")
    text = text.replace(r"\midrule", "")
    text = text.replace(r"\bottomrule", "")
    text = re.sub(r"\\begin\{tabular\}\{[^{}]+\}", "", text)
    text = text.replace(r"\end{tabular}", "")
    text = text.replace(r"\begin{table}[htbp]", "")
    text = text.replace(r"\end{table}", "")
    text = text.replace(r"\caption{", "**表/图：")
    text = re.sub(r"\*\*表/图：([^{}]+)\}", r"**表/图：\1**", text)
    text = text.replace(r"\\", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def main():
    part1 = read("part_1_ch1_ch3.tex")
    part2 = read("part_2_ch4.tex")
    part3 = read("part_3_ch5_experiments.tex")
    part4 = read("part_4_explain_ch6.tex")

    explain, ch6 = split_explain_and_ch6(part4)
    ch5 = replace_ch5_interface(part3, explain)

    combined = "\n\n".join([part1, part2, ch5, ch6])
    md = basic_tex_to_md(combined)

    header = (
        "# 毕业论文修订稿（Markdown 工作稿）\n\n"
        "> 本文件为内容定稿优先的 Markdown 工作稿。后续在本稿基础上转写 LaTeX，并完成 PDF 编译。\n\n"
    )
    OUT.write_text(header + md, encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
