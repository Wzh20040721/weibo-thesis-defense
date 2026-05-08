import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "final_thesis" / "毕业论文_final.md"


def split_cells(line: str) -> list[str]:
    line = line.strip()
    line = line.rstrip("\\")
    return [cell.strip() for cell in line.split("&")]


def convert_block(match: re.Match[str]) -> str:
    body = match.group(1)
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if not lines:
        return ""

    title = None
    table_lines: list[str] = []
    for line in lines:
        if line.startswith("**") and line.endswith("**"):
            title = line
        elif "&" in line:
            table_lines.append(line)

    if not table_lines:
        return body

    rows = [split_cells(line) for line in table_lines]
    max_cols = max(len(row) for row in rows)
    rows = [row + [""] * (max_cols - len(row)) for row in rows]

    header = rows[0]
    out: list[str] = []
    if title:
        out.append(title)
        out.append("")
    out.append("| " + " | ".join(header) + " |")
    out.append("| " + " | ".join(["---"] * max_cols) + " |")
    for row in rows[1:]:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    text = re.sub(r"```latex\s*\n(.*?)\n```", convert_block, text, flags=re.S)

    replacements = [
        ("模型 C作为", "模型 C 作为"),
        ("模型 C使用", "模型 C 使用"),
        ("模型 C既", "模型 C 既"),
        ("模型 C共", "模型 C 共"),
        ("模型 C不是", "模型 C 不是"),
        ("模型 C中", "模型 C 中"),
        ("模型 C贡献", "模型 C 贡献"),
        ("模型 C的", "模型 C 的"),
        ("模型 C测试集", "模型 C 测试集"),
        ("模型 C得到", "模型 C 得到"),
        ("模型 C基础", "模型 C 基础"),
        ("模型 C所", "模型 C 所"),
        ("模型 C开展", "模型 C 开展"),
        ("模型 D在", "模型 D 在"),
        ("模型 D的", "模型 D 的"),
        ("模型 E在", "模型 E 在"),
        ("模型 E可以", "模型 E 可以"),
        ("模型 F采用", "模型 F 采用"),
        ("模型 F适合", "模型 F 适合"),
        ("模型 F作为", "模型 F 作为"),
        ("模型 C是", "模型 C 是"),
        ("模型 D说明", "模型 D 说明"),
        ("模型 E说明", "模型 E 说明"),
        ("模型 F说明", "模型 F 说明"),
        ("最终A-F", "最终 A--F"),
        ("A-F模型", "A--F 模型"),
        ("TF-IDF词项", "TF-IDF 词项"),
        ("LDA主题", "LDA 主题"),
        ("AI术语", "AI 术语"),
        ("AI技术", "AI 技术"),
        ("AI相关", "AI 相关"),
        ("黄V", "黄 V"),
        ("SHAP结果", "SHAP 结果"),
        ("SHAP值", "SHAP 值"),
        ("SHAP均值", "SHAP 均值"),
        ("mean$|$SHAP$|$", "mean|SHAP|"),
        ("平均$mean|SHAP|$", "平均 mean|SHAP|"),
        ("$\\sum mean|SHAP|$", "sum mean|SHAP|"),
        ("mean|SHAP|", "mean_abs_SHAP"),
        ("低热度", "低关注"),
        ("低热度概率", "低关注概率"),
        ("高关注识别", "高关注识别"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)

    MD_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
