import pymupdf4llm
from pathlib import Path

pdf_path = Path(r"D:\IntrestingProgrem\clawbot\workspace\wzh毕业论文\参考文献\papers_score_0.9+\paper_8099262.pdf")
md_text = pymupdf4llm.to_markdown(str(pdf_path))
pdf_path.with_suffix(".md").write_text(md_text, encoding="utf-8")
print("done")