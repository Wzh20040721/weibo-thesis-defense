from __future__ import annotations

import pandas as pd
from chinese_calendar import is_holiday


def _publish_time_series(df: pd.DataFrame) -> pd.Series:
    if "publish_time" not in df:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    return pd.to_datetime(df["publish_time"], errors="coerce")


def _date_series(df: pd.DataFrame) -> pd.Series:
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
    else:
        dates = _publish_time_series(df)
    return dates.dt.date


def build_time_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    publish_time = _publish_time_series(df)
    date_values = _date_series(df)

    features = pd.DataFrame(index=df.index)

    if "dayofweek" in df.columns:
        dayofweek = pd.to_numeric(df["dayofweek"], errors="coerce")
    else:
        dayofweek = publish_time.dt.dayofweek
    features["dayofweek"] = dayofweek.fillna(0.0).astype(float)

    if "hour" in df.columns:
        hour = pd.to_numeric(df["hour"], errors="coerce")
    else:
        hour = publish_time.dt.hour
    features["is_am"] = hour.fillna(0.0).lt(12).astype(int)
    features["is_weekend"] = features["dayofweek"].isin([5, 6]).astype(int)

    unique_dates = pd.Index([value for value in date_values.dropna().unique()], dtype="object")
    holiday_lookup = {value: bool(is_holiday(value)) for value in unique_dates}
    features["is_holiday"] = date_values.map(holiday_lookup).eq(True).astype(int)

    return features


__all__ = ["build_time_feature_frame"]
