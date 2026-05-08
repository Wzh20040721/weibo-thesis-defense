from __future__ import annotations

from pathlib import Path

import pandas as pd

READ_ENCODINGS = ("utf-8", "gbk", "gb18030", "gb2312", "latin1")
INTERACTION_COLUMNS = ("retweet_num", "comment_num", "star_num")


def read_csv_with_encoding(filepath: str | Path) -> tuple[str, pd.DataFrame]:
    path = Path(filepath)
    for encoding in READ_ENCODINGS:
        try:
            return encoding, pd.read_csv(path, encoding=encoding)
        except Exception:
            continue
    raise ValueError(f"Cannot read file with any encoding: {path}")


def list_weibo_csv_files(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    return sorted(
        path
        for path in root.glob("weibo_posts_*.csv")
        if "情感分析" not in str(path) and "清洗后" not in str(path)
    )


def load_weibo_csvs(data_dir: str | Path) -> tuple[list[Path], pd.DataFrame]:
    files = list_weibo_csv_files(data_dir)
    frames: list[pd.DataFrame] = []
    for path in files:
        encoding, frame = read_csv_with_encoding(path)
        stamped = frame.copy()
        stamped["__source_file__"] = path.name
        stamped["__source_encoding__"] = encoding
        frames.append(stamped)

    if not frames:
        return files, pd.DataFrame()
    return files, pd.concat(frames, ignore_index=True)


def _parse_publish_time(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    values = values.mask(values.eq(""), pd.NA)
    parsed = pd.to_datetime(values, errors="coerce")

    if parsed.notna().sum() == values.notna().sum():
        return parsed

    unresolved = values.notna() & parsed.isna()
    for time_format in ("%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S"):
        if not unresolved.any():
            break
        reparsed = pd.to_datetime(values[unresolved], format=time_format, errors="coerce")
        parsed.loc[unresolved] = reparsed
        unresolved = values.notna() & parsed.isna()

    return parsed


def _interpolate_publish_time(series: pd.Series) -> pd.Series:
    if series.isna().sum() == 0:
        return series

    numeric = series.map(lambda value: value.value if pd.notna(value) else float("nan"))
    interpolated = numeric.astype("float64").interpolate(method="linear", limit_direction="both")
    rounded = interpolated.round().astype("int64")
    return pd.to_datetime(rounded, unit="ns", errors="coerce")


def clean_weibo_dataframe(
    data: pd.DataFrame,
    *,
    group_column: str | None = "__source_file__",
) -> pd.DataFrame:
    cleaned = data.copy()

    if "publish_time" in cleaned.columns:
        cleaned["publish_time"] = _parse_publish_time(cleaned["publish_time"])

    if "content_all" in cleaned.columns:
        cleaned = cleaned[cleaned["content_all"].notna()].copy()
        cleaned["content_all"] = cleaned["content_all"].astype(str)
        cleaned = cleaned[cleaned["content_all"].str.strip() != ""].copy()
        cleaned["content_all"] = cleaned["content_all"].str.strip()
        cleaned["content_all"] = cleaned["content_all"].str.replace(r"\s+", " ", regex=True)

    for column in INTERACTION_COLUMNS:
        if column not in cleaned.columns:
            continue
        numeric = pd.to_numeric(cleaned[column], errors="coerce").fillna(0)
        numeric = numeric.mask(numeric < 0, 0)
        cap = float(numeric.quantile(0.99))
        cleaned[column] = numeric.clip(upper=cap * 10).astype(int)

    if "mblogid" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["mblogid"], keep="first").copy()

    if "publish_time" in cleaned.columns:
        if group_column is not None and group_column in cleaned.columns:
            parts: list[pd.DataFrame] = []
            for _, group in cleaned.groupby(group_column, sort=False, dropna=False):
                group = group.copy()
                group["publish_time"] = _interpolate_publish_time(group["publish_time"])
                parts.append(group)
            cleaned = pd.concat(parts, ignore_index=True)
        else:
            cleaned["publish_time"] = _interpolate_publish_time(cleaned["publish_time"])

        cleaned["date"] = cleaned["publish_time"].dt.date
        cleaned["year"] = cleaned["publish_time"].dt.year
        cleaned["month"] = cleaned["publish_time"].dt.month
        cleaned["hour"] = cleaned["publish_time"].dt.hour
        cleaned["dayofweek"] = cleaned["publish_time"].dt.dayofweek

    return cleaned


__all__ = [
    "INTERACTION_COLUMNS",
    "READ_ENCODINGS",
    "clean_weibo_dataframe",
    "list_weibo_csv_files",
    "load_weibo_csvs",
    "read_csv_with_encoding",
]
