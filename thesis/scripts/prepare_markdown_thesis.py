from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


THESIS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = THESIS_DIR.parent
DEFAULT_SOURCE = REPO_ROOT / "final_thesis" / "毕业论文_final.md"
DEFAULT_OUTPUT_DIR = THESIS_DIR / "generated"
REFERENCES_DIR = REPO_ROOT / "references" / "papers"

CHINESE_CITATION_PATTERN = re.compile(r"\[\u6587\u732e\uff1a([^\]]+)\]")
IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
PANDOC_KEY_PATTERN = re.compile(r"@([A-Za-z0-9_:\-]+)")
NON_CITATION_AT_PATTERN = re.compile(r"@(?=[\u4e00-\u9fff])")
CAPTIONED_PIPE_TABLE_RE = re.compile(
    r"```{=latex}\s*\n"
    r"\{\\centering\\captionof\{table\}\{(?P<caption>.*?)\}\\label\{(?P<label>.*?)\}(?:\\par)?\}\s*\n"
    r"```\s*\n"
    r"(?P<table>(?:^\|.*(?:\n|$))+)",
    re.MULTILINE,
)

LATEX_REPLACEMENTS = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare thesis-side generated assets from the Markdown source."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Path to the Markdown thesis source.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated frontmatter/body assets.",
    )
    return parser.parse_args()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def find_h1_sections(text: str) -> list[tuple[str, int, int]]:
    pattern = re.compile(r"^# (.+?)\s*$", re.MULTILINE)
    return [(match.group(1).strip(), match.start(), match.end()) for match in pattern.finditer(text)]


def get_h1_section(text: str, heading: str) -> str:
    sections = find_h1_sections(text)
    for index, (name, _start, content_start) in enumerate(sections):
        if name != heading:
            continue
        end = sections[index + 1][1] if index + 1 < len(sections) else len(text)
        return text[content_start:end].strip()
    raise ValueError(f"Missing H1 heading: {heading}")


def get_h1_start(text: str, heading: str) -> int:
    for name, start, _content_start in find_h1_sections(text):
        if name == heading:
            return start
    raise ValueError(f"Missing H1 heading: {heading}")


def escape_latex(text: str) -> str:
    escaped = "".join(LATEX_REPLACEMENTS.get(char, char) for char in text)
    return escaped.replace("\r\n", "\n")


def extract_abstract_and_keywords(section_text: str, keyword_label: str) -> tuple[str, str]:
    lines = section_text.strip().splitlines()
    keyword_prefix = f"**{keyword_label}**"
    keyword_index = None
    keyword_value = ""

    for index, line in enumerate(lines):
        if line.startswith(keyword_prefix):
            keyword_index = index
            keyword_value = line[len(keyword_prefix) :].strip()
            if keyword_value.startswith(":"):
                keyword_value = keyword_value[1:].strip()
            if keyword_value.startswith("："):
                keyword_value = keyword_value[1:].strip()
            break

    if keyword_index is None:
        raise ValueError(f"Missing keyword line for {keyword_label}")

    abstract = "\n".join(lines[:keyword_index]).strip()
    return abstract, keyword_value


def normalize_citations(text: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        keys = [key.strip() for key in match.group(1).split(",") if key.strip()]
        return "[" + "; ".join(f"@{key}" for key in keys) + "]"

    return CHINESE_CITATION_PATTERN.sub(replacer, text)


def normalize_image_paths(text: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        alt_text = match.group(1)
        raw_path = match.group(2).strip()
        if raw_path.startswith(("http://", "https://", "../", "./", "/")):
            new_path = raw_path
        else:
            new_path = f"../final_thesis/{raw_path}"
        return f"![{alt_text}]({new_path})"

    return IMAGE_PATTERN.sub(replacer, text)


def normalize_noncitation_ats(text: str) -> str:
    return NON_CITATION_AT_PATTERN.sub(r"\@", text)


def normalize_known_caption_text(text: str) -> str:
    return text.replace(r"\(\ln(\)总互动量 \(+1)\)", "ln(总互动量+1)")


def convert_captioned_pipe_tables(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        caption = match.group("caption").strip()
        label = match.group("label").strip()
        table = match.group("table").rstrip()
        return f"{table}\n\nTable: {caption} {{#{label}}}\n"

    return CAPTIONED_PIPE_TABLE_RE.sub(repl, text)


def build_frontmatter_tex(
    abstract_cn: str,
    keywords_cn: str,
    abstract_en: str,
    keywords_en: str,
) -> str:
    paragraphs_cn = [escape_latex(paragraph.strip()) for paragraph in abstract_cn.split("\n\n") if paragraph.strip()]
    paragraphs_en = [escape_latex(paragraph.strip()) for paragraph in abstract_en.split("\n\n") if paragraph.strip()]

    return "\n".join(
        [
            "% Auto-generated by scripts/prepare_markdown_thesis.py",
            r"\chapter*{摘要}",
            "",
            r"\begin{abstract}",
            "",
            "\n\n".join(paragraphs_cn),
            r"\end{abstract}",
            rf"\keywordscn{{{escape_latex(keywords_cn)}}}",
            "",
            r"\chapter*{Abstract}",
            "",
            r"\begin{abstract}",
            "",
            "\n\n".join(paragraphs_en),
            r"\end{abstract}",
            rf"\keywordsen{{{escape_latex(keywords_en)}}}",
            "",
        ]
    )


def collect_bib_files() -> list[Path]:
    return sorted(REFERENCES_DIR.glob("*.bib"))


def build_bib_resources_tex(bib_files: list[Path]) -> str:
    lines = ["% Auto-generated by scripts/prepare_markdown_thesis.py"]
    for bib_file in bib_files:
        relative_path = bib_file.relative_to(REPO_ROOT).as_posix()
        lines.append(rf"\addbibresource{{../{relative_path}}}")
    if len(lines) == 1:
        lines.append("% No bibliography files were found in ../references/papers")
    lines.append("")
    return "\n".join(lines)


def extract_citation_keys(text: str) -> list[str]:
    keys: set[str] = set()
    for block in CHINESE_CITATION_PATTERN.findall(text):
        for key in block.split(","):
            normalized = key.strip()
            if normalized:
                keys.add(normalized)
    keys.update(PANDOC_KEY_PATTERN.findall(text))
    return sorted(keys)


def extract_bib_keys(bib_files: list[Path]) -> set[str]:
    keys: set[str] = set()
    entry_pattern = re.compile(r"@\w+\{([^,]+),")
    for bib_file in bib_files:
        content = bib_file.read_text(encoding="utf-8", errors="ignore")
        keys.update(entry_pattern.findall(content))
    return keys


def build_citation_audit(source_path: Path, cited_keys: list[str], bib_files: list[Path], missing_keys: list[str]) -> str:
    lines = [
        "Citation audit",
        f"Source Markdown: {source_path.as_posix()}",
        "",
        "Scanned bibliography files:",
    ]
    lines.extend(f"- {bib_file.relative_to(REPO_ROOT).as_posix()}" for bib_file in bib_files)
    if not bib_files:
        lines.append("- (none)")
    lines.extend(
        [
            "",
            f"Cited keys ({len(cited_keys)}):",
        ]
    )
    lines.extend(f"- {key}" for key in cited_keys)
    if not cited_keys:
        lines.append("- (none)")
    lines.extend(
        [
            "",
            f"Missing keys ({len(missing_keys)}):",
        ]
    )
    lines.extend(f"- {key}" for key in missing_keys)
    if not missing_keys:
        lines.append("- (none)")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    source_path = args.source.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        markdown_text = read_text(source_path)
        abstract_cn_section = get_h1_section(markdown_text, "摘要")
        abstract_en_section = get_h1_section(markdown_text, "Abstract")
        body_markdown = markdown_text[get_h1_start(markdown_text, "绪论") :].strip()

        abstract_cn, keywords_cn = extract_abstract_and_keywords(abstract_cn_section, "关键词：")
        abstract_en, keywords_en = extract_abstract_and_keywords(abstract_en_section, "Keywords:")

        prepared_body = normalize_known_caption_text(
            convert_captioned_pipe_tables(
                normalize_noncitation_ats(normalize_image_paths(normalize_citations(body_markdown)))
            )
        )
        frontmatter_tex = build_frontmatter_tex(abstract_cn, keywords_cn, abstract_en, keywords_en)

        bib_files = collect_bib_files()
        bib_resources_tex = build_bib_resources_tex(bib_files)

        cited_keys = extract_citation_keys(markdown_text)
        bib_keys = extract_bib_keys(bib_files)
        missing_keys = [key for key in cited_keys if key not in bib_keys]
        citation_audit = build_citation_audit(source_path, cited_keys, bib_files, missing_keys)

        (output_dir / "frontmatter.tex").write_text(frontmatter_tex, encoding="utf-8")
        (output_dir / "body.md").write_text(prepared_body + "\n", encoding="utf-8")
        (output_dir / "bib_resources.tex").write_text(bib_resources_tex, encoding="utf-8")
        (output_dir / "citation_audit.txt").write_text(citation_audit, encoding="utf-8")
    except Exception as exc:  # pragma: no cover - script-style error path
        print(f"Failed to prepare thesis sources: {exc}", file=sys.stderr)
        return 1

    print(f"Generated frontmatter/body assets in {output_dir}")
    if missing_keys:
        print("Missing bibliography keys:")
        for key in missing_keys:
            print(f"  - {key}")
    else:
        print("All cited keys were found in the scanned .bib files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
