from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from weibo_thesis.literature import sync_literature


def main() -> None:
    repo_root = ROOT.parent
    reference_dir = repo_root / "参考文献"
    output_dir = reference_dir / "codex"
    selected, csv_path, md_path = sync_literature(reference_dir, output_dir)
    counts = Counter(row.get("pdf_status", "missing") or "missing" for row in selected)
    print(f"Wrote {len(selected)} selected papers to {csv_path}")
    print(f"Wrote markdown summary to {md_path}")
    print(f"PDF statuses: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
