"""Time-derived features.

This module provides temporal features extracted from publish_time:
- Day of week
- Hour indicators (AM/PM)
- Weekend indicators
- Holiday indicators
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from chinese_calendar import is_holiday

from .base import FeatureGroup, FeatureResult, register_feature_group


@dataclass
class TimeFeatureGroup(FeatureGroup):
    """Time-derived feature group.

    Individual features:
    - dayofweek: Day of week (0=Monday, 6=Sunday)
    - is_am: Whether posted in AM (hour < 12)
    - is_weekend: Whether posted on Saturday or Sunday
    - is_holiday: Whether posted on a Chinese holiday
    """

    name: str = "time_features"

    enabled_features: dict[str, bool] = field(default_factory=lambda: {
        "dayofweek": True,
        "is_am": True,
        "is_weekend": True,
        "is_holiday": True,
    })

    def _get_publish_time(self, df: pd.DataFrame) -> pd.Series:
        """Extract publish_time series from DataFrame."""
        if "publish_time" not in df.columns:
            return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        return pd.to_datetime(df["publish_time"], errors="coerce")

    def _get_date(self, df: pd.DataFrame) -> pd.Series:
        """Extract date series from DataFrame."""
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce")
        else:
            dates = self._get_publish_time(df)
        return dates.dt.date

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build all enabled time features.

        Args:
            df: DataFrame with time columns
            fit: Ignored for this group

        Returns:
            FeatureResult with time features
        """
        publish_time = self._get_publish_time(df)
        date_values = self._get_date(df)

        features = pd.DataFrame(index=df.index)
        enabled = self.enabled_features

        if enabled.get("dayofweek", True):
            if "dayofweek" in df.columns:
                dayofweek = pd.to_numeric(df["dayofweek"], errors="coerce")
            else:
                dayofweek = publish_time.dt.dayofweek
            features["dayofweek"] = dayofweek.fillna(0.0).astype(float)

        if enabled.get("is_am", True):
            if "hour" in df.columns:
                hour = pd.to_numeric(df["hour"], errors="coerce")
            else:
                hour = publish_time.dt.hour
            features["is_am"] = hour.fillna(0.0).lt(12).astype(int)

        if enabled.get("is_weekend", True):
            if "dayofweek" in features.columns:
                features["is_weekend"] = features["dayofweek"].isin([5, 6]).astype(int)
            elif "dayofweek" in df.columns:
                dow = pd.to_numeric(df["dayofweek"], errors="coerce").fillna(0)
                features["is_weekend"] = dow.isin([5, 6]).astype(int)
            else:
                features["is_weekend"] = publish_time.dt.dayofweek.isin([5, 6]).astype(int)

        if enabled.get("is_holiday", True):
            unique_dates = pd.Index([v for v in date_values.dropna().unique()], dtype=object)
            holiday_lookup = {value: bool(is_holiday(value)) for value in unique_dates}
            features["is_holiday"] = date_values.map(holiday_lookup).eq(True).astype(int)

        # Add prefix to feature names
        feature_names = [f"time__{col}" for col in features.columns]
        matrix = sparse.csr_matrix(features.to_numpy(dtype=float))

        return FeatureResult(
            matrix=matrix,
            feature_names=feature_names,
            metadata={"time_features": features.to_dict()},
        )

    def get_feature_names(self) -> list[str]:
        """Return list of feature names produced by this group."""
        return [f"time__{name}" for name, enabled in self.enabled_features.items() if enabled]


def build_time_features(
    df: pd.DataFrame,
    enabled_features: dict[str, bool] | None = None,
    fit: bool = True,
) -> FeatureResult:
    """Convenience function to build time features.

    Args:
        df: Input DataFrame
        enabled_features: Dict of feature_name -> enabled
        fit: Ignored for this group

    Returns:
        FeatureResult with time features
    """
    group = TimeFeatureGroup(
        enabled_features=enabled_features if enabled_features else {}
    )
    return group.build(df, fit=fit)


# Register the feature group
register_feature_group(TimeFeatureGroup)
