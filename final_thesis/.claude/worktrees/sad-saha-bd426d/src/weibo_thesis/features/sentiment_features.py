"""Sentiment-derived features.

This module provides sentiment features from pre-computed sentiment scores:
- Sentiment score (per-post)
- Daily sentiment index
- Monthly mean sentiment index
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from .base import FeatureGroup, FeatureResult, register_feature_group

# Default paths
DEFAULT_SENTIMENT_DIR = Path(__file__).resolve().parents[4] / "data" / "cleaned" / "sentiment"
DAILY_SENTIMENT_FILE = Path("中文微博日度情感分析结果") / "日度情感分析_总体结果.csv"


@dataclass
class SentimentFeatureGroup(FeatureGroup):
    """Sentiment feature group from pre-computed sentiment scores.

    Individual features:
    - sentiment_score: Per-post sentiment score from Excel files
    - sentiment_index_daily: Daily sentiment index
    - sentiment_index_monthly_mean: Monthly mean of daily sentiment index
    """

    name: str = "sentiment_features"

    # Path to sentiment data directory
    sentiment_dir: Path = field(default_factory=lambda: DEFAULT_SENTIMENT_DIR)

    # Cache path for sentiment by mid mapping
    cache_root: Path | None = None

    enabled_features: dict[str, bool] = field(default_factory=lambda: {
        "sentiment_score": True,
        "sentiment_index_daily": True,
        "sentiment_index_monthly_mean": True,
    })

    # Internal cache for sentiment mapping
    _sentiment_by_mid: dict[int, float] | None = field(default=None, repr=False)
    _daily_sentiment: pd.DataFrame | None = field(default=None, repr=False)

    def _build_sentiment_by_mid(self) -> dict[int, float]:
        """Build mapping from mid to sentiment score from Excel files."""
        if self._sentiment_by_mid is not None:
            return self._sentiment_by_mid

        # Check cache first
        cache_path = None
        if self.cache_root:
            cache_path = self.cache_root / "sentiment_by_mid.joblib"
            if cache_path.exists():
                try:
                    cached = joblib.load(cache_path)
                    if isinstance(cached, dict) and cached:
                        self._sentiment_by_mid = {int(k): float(v) for k, v in cached.items()}
                        return self._sentiment_by_mid
                except Exception:
                    pass

        # Build from Excel files
        sentiment_dir = self.sentiment_dir / "中文微博情感分析结果（非日度）"
        if not sentiment_dir.exists():
            self._sentiment_by_mid = {}
            return self._sentiment_by_mid

        mapping: dict[int, float] = {}
        for path in sorted(sentiment_dir.glob("*.xlsx")):
            try:
                df = pd.read_excel(path, engine="openpyxl")
            except Exception:
                continue

            if "mid" in df.columns and "情感分数" in df.columns:
                mids = pd.to_numeric(df["mid"], errors="coerce").round().astype("Int64")
                scores = pd.to_numeric(df["情感分数"], errors="coerce")
                for mid_val, score_val in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
                    if pd.isna(mid_val) or pd.isna(score_val):
                        continue
                    mapping[int(mid_val)] = float(score_val)

        # Cache the result
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                joblib.dump(mapping, cache_path)
            except Exception:
                pass

        self._sentiment_by_mid = mapping
        return mapping

    def _load_daily_sentiment(self) -> pd.DataFrame:
        """Load daily sentiment index from CSV."""
        if self._daily_sentiment is not None:
            return self._daily_sentiment

        daily_file = self.sentiment_dir / DAILY_SENTIMENT_FILE
        if not daily_file.exists():
            return pd.DataFrame(columns=["date", "sentiment_index_daily", "sentiment_index_monthly_mean"])

        frame = pd.read_csv(daily_file, encoding="utf-8-sig")

        # Detect columns
        date_col = next((c for c in frame.columns if "日期" in str(c)), None)
        index_col = next((c for c in frame.columns if "情感指数" in str(c)), None)

        if date_col is None or index_col is None:
            return pd.DataFrame(columns=["date", "sentiment_index_daily", "sentiment_index_monthly_mean"])

        frame = frame[[date_col, index_col]].copy()
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
        frame[index_col] = pd.to_numeric(frame[index_col], errors="coerce")
        frame = frame.dropna(subset=[date_col, index_col]).copy()
        frame["date"] = frame[date_col].dt.strftime("%Y-%m-%d")
        frame["year"] = frame[date_col].dt.year.astype(int)
        frame["month"] = frame[date_col].dt.month.astype(int)
        frame["sentiment_index_daily"] = frame[index_col].astype(float)

        # Compute monthly mean
        monthly = (
            frame.groupby(["year", "month"], dropna=False)["sentiment_index_daily"]
            .mean()
            .reset_index()
            .rename(columns={"sentiment_index_daily": "sentiment_index_monthly_mean"})
        )
        merged = frame.merge(monthly, on=["year", "month"], how="left")
        self._daily_sentiment = merged[["date", "sentiment_index_daily", "sentiment_index_monthly_mean"]]
        return self._daily_sentiment

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build all enabled sentiment features.

        Args:
            df: DataFrame with 'mid' and/or 'date' columns
            fit: Ignored for this group

        Returns:
            FeatureResult with sentiment features
        """
        features = pd.DataFrame(index=df.index)
        enabled = self.enabled_features

        # Sentiment score from mid mapping
        if enabled.get("sentiment_score", True):
            mid_map = self._build_sentiment_by_mid()
            mids = df.get("mid", pd.Series([pd.NA] * len(df), index=df.index))
            numeric_mids = pd.to_numeric(mids, errors="coerce").round().astype("Int64")
            sentiment_score = numeric_mids.map(mid_map).astype(float)
            features["sentiment_score"] = sentiment_score

        # Daily and monthly sentiment indices
        daily = self._load_daily_sentiment()
        if daily.empty:
            features["sentiment_index_daily"] = np.nan
            features["sentiment_index_monthly_mean"] = np.nan
        else:
            # Get date series
            date_series = df.get("date")
            if date_series is None:
                publish_time = pd.to_datetime(
                    df.get("publish_time", pd.Series([pd.NaT] * len(df), index=df.index)),
                    errors="coerce",
                )
                date_series = publish_time.dt.strftime("%Y-%m-%d")
            date_series = date_series.fillna("").astype(str)

            daily_map = dict(zip(daily["date"], daily["sentiment_index_daily"]))
            monthly_map = dict(zip(daily["date"], daily["sentiment_index_monthly_mean"]))
            features["sentiment_index_daily"] = date_series.map(daily_map).astype(float)
            features["sentiment_index_monthly_mean"] = date_series.map(monthly_map).astype(float)

        # Fill NaN with column mean
        for col in features.columns:
            if features[col].isna().any():
                mean_val = features[col].mean()
                if np.isnan(mean_val):
                    mean_val = 0.0
                features[col] = features[col].fillna(mean_val)

        # Add prefix to feature names
        feature_names = [f"sentiment__{col}" for col in features.columns]
        matrix = sparse.csr_matrix(features.to_numpy(dtype=float))

        return FeatureResult(
            matrix=matrix,
            feature_names=feature_names,
            metadata={"sentiment_features": features.to_dict()},
        )

    def get_feature_names(self) -> list[str]:
        """Return list of feature names produced by this group."""
        return [f"sentiment__{name}" for name, enabled in self.enabled_features.items() if enabled]


def build_sentiment_features(
    df: pd.DataFrame,
    enabled_features: dict[str, bool] | None = None,
    fit: bool = True,
    sentiment_dir: Path | None = None,
    cache_root: Path | None = None,
) -> FeatureResult:
    """Convenience function to build sentiment features.

    Args:
        df: Input DataFrame
        enabled_features: Dict of feature_name -> enabled
        fit: Ignored for this group
        sentiment_dir: Path to sentiment data directory
        cache_root: Path for caching

    Returns:
        FeatureResult with sentiment features
    """
    group = SentimentFeatureGroup(
        sentiment_dir=sentiment_dir if sentiment_dir else DEFAULT_SENTIMENT_DIR,
        cache_root=cache_root,
        enabled_features=enabled_features if enabled_features else {},
    )
    return group.build(df, fit=fit)


# Register the feature group
register_feature_group(SentimentFeatureGroup)
