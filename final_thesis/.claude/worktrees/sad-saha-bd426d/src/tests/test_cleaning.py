from __future__ import annotations

import pandas as pd

from weibo_thesis.cleaning import clean_weibo_dataframe


def test_clean_weibo_dataframe_parses_mixed_datetime_formats_and_interpolates_true_gaps():
    merged = pd.DataFrame(
        {
            "__source_file__": [
                "utf8_part.csv",
                "utf8_part.csv",
                "gb18030_part.csv",
                "gb18030_part.csv",
                "gb18030_part.csv",
            ],
            "publish_time": [
                "2021-02-26 10:00:00",
                "2021-03-26 18:52:00",
                "2021/2/27 10:55",
                None,
                "2021/2/27 10:51",
            ],
            "content_all": ["A", "B", "C", "D", "E"],
            "retweet_num": [1, 2, 3, 4, 5],
            "comment_num": [0, 1, 2, 3, 4],
            "star_num": [5, 4, 3, 2, 1],
            "mblogid": ["a", "b", "c", "d", "e"],
        }
    )

    cleaned = clean_weibo_dataframe(merged, group_column="__source_file__")

    assert cleaned["publish_time"].isna().sum() == 0
    assert cleaned["year"].tolist() == [2021, 2021, 2021, 2021, 2021]
    assert cleaned.loc[cleaned["mblogid"] == "c", "publish_time"].item() == pd.Timestamp(
        "2021-02-27 10:55:00"
    )
    assert cleaned.loc[cleaned["mblogid"] == "d", "publish_time"].item() == pd.Timestamp(
        "2021-02-27 10:53:00"
    )
