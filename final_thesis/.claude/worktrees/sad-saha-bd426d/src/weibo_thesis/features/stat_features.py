"""Statistical features from engagement metrics.

This module provides statistical features derived from engagement columns:
- Raw engagement counts (retweet, comment, star)
- Log-transformed engagement
- Engagement ratios
- Engagement percentiles
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .base import FeatureGroup, FeatureResult, register_feature_group

# Default engagement columns
ENGAGEMENT_COLUMNS = ["comment_num", "star_num", "retweet_num"]


@dataclass
class StatFeatureGroup(FeatureGroup):
    """Statistical feature group from engagement metrics.

    Individual features:
    - Raw engagement counts (comment_num, star_num, retweet_num)
    - Log-transformed engagement (log_comment, log_star, log_retweet)
    - Total engagement
    - Engagement ratios
    """

    name: str = "stat_features"

    # Columns to use for engagement features
    engagement_columns: list[str] = field(default_factory=lambda: ENGAGEMENT_COLUMNS.copy())

    enabled_features: dict[str, bool] = field(default_factory=lambda: {
        "comment_num": True,
        "star_num": True,
        "retweet_num": True,
        "log_comment": True,
        "log_star": True,
        "log_retweet": True,
        "total_engagement": True,
        "engagement_ratio_comment_star": True,
        "engagement_ratio_retweet_comment": True,
    })

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build all enabled statistical features.

        Args:
            df: DataFrame with engagement columns
            fit: Ignored for this group

        Returns:
            FeatureResult with statistical features
        """
        features = pd.DataFrame(index=df.index)
        enabled = self.enabled_features

        # Get engagement data
        eng_data = pd.DataFrame(index=df.index)
        for col in self.engagement_columns:
            if col in df.columns:
                eng_data[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

        # Raw engagement counts
        if enabled.get("comment_num", True) and "comment_num" in eng_data.columns:
            features["comment_num"] = eng_data["comment_num"].astype(float)

        if enabled.get("star_num", True) and "star_num" in eng_data.columns:
            features["star_num"] = eng_data["star_num"].astype(float)

        if enabled.get("retweet_num", True) and "retweet_num" in eng_data.columns:
            features["retweet_num"] = eng_data["retweet_num"].astype(float)

        # Log-transformed engagement (add 1 to avoid log(0))
        if enabled.get("log_comment", True) and "comment_num" in eng_data.columns:
            features["log_comment"] = np.log1p(eng_data["comment_num"])

        if enabled.get("log_star", True) and "star_num" in eng_data.columns:
            features["log_star"] = np.log1p(eng_data["star_num"])

        if enabled.get("log_retweet", True) and "retweet_num" in eng_data.columns:
            features["log_retweet"] = np.log1p(eng_data["retweet_num"])

        # Total engagement
        if enabled.get("total_engagement", True):
            features["total_engagement"] = eng_data[self.engagement_columns].sum(axis=1).astype(float)
            features["log_total_engagement"] = np.log1p(features["total_engagement"])

        # Engagement ratios
        if enabled.get("engagement_ratio_comment_star", True):
            comment = eng_data.get("comment_num", pd.Series(0, index=df.index))
            star = eng_data.get("star_num", pd.Series(0, index=df.index))
            total = comment + star
            features["engagement_ratio_comment_star"] = comment / total.replace(0, 1)

        if enabled.get("engagement_ratio_retweet_comment", True):
            retweet = eng_data.get("retweet_num", pd.Series(0, index=df.index))
            comment = eng_data.get("comment_num", pd.Series(0, index=df.index))
            total = retweet + comment
            features["engagement_ratio_retweet_comment"] = retweet / total.replace(0, 1)

        # Add prefix to feature names
        feature_names = [f"stat__{col}" for col in features.columns]
        matrix = sparse.csr_matrix(features.to_numpy(dtype=float))

        return FeatureResult(
            matrix=matrix,
            feature_names=feature_names,
            metadata={"stat_features": features.to_dict()},
        )

    def get_feature_names(self) -> list[str]:
        """Return list of feature names produced by this group."""
        return [f"stat__{name}" for name, enabled in self.enabled_features.items() if enabled]


def build_stat_features(
    df: pd.DataFrame,
    enabled_features: dict[str, bool] | None = None,
    fit: bool = True,
) -> FeatureResult:
    """Convenience function to build statistical features.

    Args:
        df: Input DataFrame
        enabled_features: Dict of feature_name -> enabled
        fit: Ignored for this group

    Returns:
        FeatureResult with statistical features
    """
    group = StatFeatureGroup(
        enabled_features=enabled_features if enabled_features else {}
    )
    return group.build(df, fit=fit)


# Register the feature group
register_feature_group(StatFeatureGroup)
