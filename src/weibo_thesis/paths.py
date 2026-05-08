from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw_dir: Path
    raw_origin_dir: Path
    raw_sentiment_dir: Path
    sentiment_nondaily_dir: Path
    sentiment_daily_dir: Path
    sentiment_daily_csv: Path
    clean_dir: Path
    basic_clean_csv: Path
    labels_dir: Path
    features_dir: Path
    tfidf_cache_dir: Path
    output_dir: Path
    feature_cache_dir: Path
    literature_dir: Path
    thesis_dir: Path


def project_paths(
    clean_csv_name: Optional[str] = "basic_clean.csv",
    label_method: str = "hot_binary_v1",
    feature_set: str = "base",
) -> ProjectPaths:
    root = Path(__file__).resolve().parents[3]
    data_dir = root / "data"
    
    raw_dir = data_dir / "raw"
    raw_origin_dir = raw_dir / "basic_origin_data"
    raw_sentiment_dir = raw_dir / "sentiment"
    sentiment_nondaily_dir = raw_sentiment_dir / "中文微博情感分析结果（非日度）"
    sentiment_daily_dir = raw_sentiment_dir / "中文微博日度情感分析结果"
    sentiment_daily_csv = sentiment_daily_dir / "日度情感分析_总体结果.csv"
    
    clean_dir = data_dir / "clean"
    basic_clean_csv = clean_dir / clean_csv_name
    labels_dir = clean_dir / "labels"
    features_dir = clean_dir / "features"
    tfidf_cache_dir = clean_dir / "tfidf_cache"
    
    return ProjectPaths(
        root=root,
        raw_dir=raw_dir,
        raw_origin_dir=raw_origin_dir,
        raw_sentiment_dir=raw_sentiment_dir,
        sentiment_nondaily_dir=sentiment_nondaily_dir,
        sentiment_daily_dir=sentiment_daily_dir,
        sentiment_daily_csv=sentiment_daily_csv,
        clean_dir=clean_dir,
        basic_clean_csv=basic_clean_csv,
        labels_dir=labels_dir,
        features_dir=features_dir,
        tfidf_cache_dir=tfidf_cache_dir,
        output_dir=root / "experiments" / "analysis",
        feature_cache_dir=root / "experiments" / "analysis" / "cache" / "features",
        literature_dir=root / "references" / "codex",
        thesis_dir=root / "thesis",
    )


PATHS = project_paths()
