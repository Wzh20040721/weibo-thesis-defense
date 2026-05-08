from __future__ import annotations

from typing import Any

import pandas as pd


def sentiment_feature_frame(df: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """Return sentiment-related features aligned with df.index.

    The default implementation is intentionally lightweight so unit tests and
    environments without external sentiment artifacts can still run. Production
    scripts may monkeypatch or extend this to load cached sentiment results.
    """

    return pd.DataFrame(
        {
            "sentiment_score": 0.0,
            "sentiment_daily_index": 0.0,
        },
        index=df.index,
    )


__all__ = ["sentiment_feature_frame"]

