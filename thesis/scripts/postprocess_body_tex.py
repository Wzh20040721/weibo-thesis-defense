from __future__ import annotations

import argparse
import re
from pathlib import Path


CAPTION_BLOCK_RE = re.compile(
    r"\{\s*\\centering\\captionof\{table\}\{(?P<caption>.*?)\}\\label\{(?P<label>.*?)\}\\par\s*\}\s*\n\s*"
    r"\{\s*\\def\\LTcaptype\{none\} % do not increment counter\s*\n"
    r"(?P<longtable_begin>\\begin\{longtable\}\[\]\{.*?\})\n",
    re.DOTALL,
)


def merge_table_captions(tex: str) -> str:
    def repl(match: re.Match[str]) -> str:
        caption = match.group("caption")
        label = match.group("label")
        longtable_begin = match.group("longtable_begin")
        return (
            f"{longtable_begin}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n"
        )

    merged = CAPTION_BLOCK_RE.sub(repl, tex)
    merged = re.sub(r"\\end\{longtable\}\s*\n\s*\}", r"\\end{longtable}", merged)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-process generated body.tex for thesis layout.")
    parser.add_argument("tex_path", type=Path, help="Path to generated body.tex")
    args = parser.parse_args()

    tex_path = args.tex_path.resolve()
    original = tex_path.read_text(encoding="utf-8")
    updated = merge_table_captions(original)

    if updated != original:
        tex_path.write_text(updated, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
