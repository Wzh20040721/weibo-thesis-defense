from __future__ import annotations

from pathlib import Path

import pandas as pd

from .paths import project_paths

ENGAGEMENT_COLUMNS = ("star_num", "comment_num", "retweet_num")
TIME_COLUMNS = ("year", "month", "hour", "dayofweek")
TEXT_COLUMNS = ("content_all", "publish_time")


def load_raw_weibo_csv(path: str | Path | None = None) -> pd.DataFrame:
    csv_path = Path(path) if path is not None else project_paths().raw_csv
    df = pd.read_csv(csv_path)

    for column in (*ENGAGEMENT_COLUMNS, *TIME_COLUMNS):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0).astype(float)

    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].fillna("").astype(str)

    return df
