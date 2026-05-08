from pathlib import Path
from runpy import run_path


def test_build_thesis_package_scaffolds_thesis_markdown_and_figures():
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_thesis_package.py"

    run_path(script, run_name="__main__")

    thesis_dir = Path(__file__).resolve().parents[2] / "论文"
    thesis_md = thesis_dir / "毕业论文.md"
    figures_gitkeep = thesis_dir / "figures" / ".gitkeep"

    assert thesis_md.exists()
    assert figures_gitkeep.exists()

    content = thesis_md.read_text(encoding="utf-8")
    assert "## 摘要" in content
    assert "## 研究方法" in content
