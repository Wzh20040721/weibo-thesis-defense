from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw_csv: Path
    sentiment_daily_csv: Path
    output_dir: Path
    feature_cache_dir: Path
    literature_dir: Path
    thesis_dir: Path


def project_paths() -> ProjectPaths:
    root = Path(__file__).resolve().parents[3]
    return ProjectPaths(
        root=root,
        raw_csv=root / "data" / "cleaned" / "weibo_ai_cleaned.csv",
        sentiment_daily_csv=(
            root
            / "data"
            / "cleaned"
            / "sentiment"
            / "中文微博日度情感分析结果"
            / "日度情感分析_总体结果.csv"
        ),
        output_dir=root / "experiments" / "analysis",
        feature_cache_dir=root / "experiments" / "analysis" / "cache" / "features",
        literature_dir=root / "references" / "codex",
        thesis_dir=root / "thesis",
    )
