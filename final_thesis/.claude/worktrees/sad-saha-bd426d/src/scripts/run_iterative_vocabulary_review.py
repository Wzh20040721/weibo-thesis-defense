from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.features import run_iterative_vocabulary_review
from weibo_thesis.paths import project_paths


def main() -> list[dict]:
    paths = project_paths()
    output_dir = paths.output_dir / "vocabulary_reviews"
    raw_df = load_raw_weibo_csv(paths.raw_csv)
    text_series = raw_df.get("content_all", raw_df.iloc[:, 0].astype(str))

    history = run_iterative_vocabulary_review(
        text_series,
        output_dir=output_dir,
        max_features=30,
        max_rounds=10,
    )

    summary = {
        "iterations": len(history),
        "output_dir": str(output_dir),
        "final_vocabulary_path": history[-1]["vocabulary_path"] if history else None,
        "final_removed_terms": history[-1]["removed_terms"] if history else [],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return history


if __name__ == "__main__":
    main()
