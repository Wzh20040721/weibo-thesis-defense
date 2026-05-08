from pathlib import Path

import numpy as np
import pandas as pd
import weibo_thesis.labeling as labeling_module

from weibo_thesis.data import load_raw_weibo_csv
from weibo_thesis.labeling import build_labels, split_dataset


def test_load_raw_weibo_csv_coerces_numeric_columns_and_text(tmp_path: Path):
    source = tmp_path / "weibo_ai_cleaned.csv"
    pd.DataFrame(
        {
            "star_num": ["1", "bad", None],
            "comment_num": [0, "3", ""],
            "retweet_num": ["4", None, "7"],
            "content_all": ["第一条", None, 123],
        }
    ).to_csv(source, index=False, encoding="utf-8-sig")

    loaded = load_raw_weibo_csv(source)

    assert loaded["star_num"].tolist() == [1.0, 0.0, 0.0]
    assert loaded["comment_num"].tolist() == [0.0, 3.0, 0.0]
    assert loaded["retweet_num"].tolist() == [4.0, 0.0, 7.0]
    assert loaded["content_all"].tolist() == ["第一条", "", "123"]


def test_build_labels_returns_entropy_weights_and_binary_target(monkeypatch):
    df = pd.DataFrame(
        {
            "comment_num": [0, 1, 2, 3, 4],
            "star_num": [4, 3, 2, 1, 0],
            "retweet_num": [0, 0, 0, 0, 1],
        }
    )

    captured: dict[str, object] = {}

    def fake_entropy_weights(frame: pd.DataFrame, columns):
        captured["rows"] = frame.index.tolist()
        captured["columns"] = tuple(columns)
        return {"comment_num": 0.5, "star_num": 0.3, "retweet_num": 0.2}

    monkeypatch.setattr(labeling_module, "_entropy_weights", fake_entropy_weights)
    labeled, weights, threshold = build_labels(df)

    assert captured["columns"] == ("comment_num", "star_num", "retweet_num")
    assert captured["rows"] == [4]
    assert weights == {"comment_num": 0.5, "star_num": 0.3, "retweet_num": 0.2}

    expected_heat_score = np.array([0.3, 0.35, 0.4, 0.45, 0.7])
    assert np.allclose(labeled["heat_score"], expected_heat_score)
    assert np.isclose(threshold, labeled["heat_score"].quantile(0.8))
    assert labeled["is_hot"].tolist() == [0, 0, 0, 0, 1]
    assert labeled.attrs["selection_quantile"] == 0.8
    assert labeled.attrs["label_quantile"] == 0.8
    assert labeled.attrs["selection_subset_rows"] == 1
    assert np.isclose(labeled.attrs["selection_threshold"], 4.2)


def test_build_labels_exposes_heat_label_alias_consistently():
    df = pd.DataFrame(
        {
            "comment_num": [0, 1, 2, 3, 4],
            "star_num": [4, 3, 2, 1, 0],
            "retweet_num": [0, 0, 0, 0, 1],
        }
    )

    labeled, _, _ = build_labels(df)

    assert "heat_label" in labeled.columns
    assert labeled["heat_label"].tolist() == labeled["is_hot"].tolist()


def test_build_top5_labels_adds_parallel_fields_and_uses_strict_cutoff(monkeypatch):
    build_top5_labels = getattr(labeling_module, "build_top5_labels", None)
    assert callable(build_top5_labels)

    rows = []
    for _ in range(94):
        rows.append({"retweet_num": 0, "comment_num": 0, "star_num": 0})
    for _ in range(2):
        rows.append({"retweet_num": 5, "comment_num": 0, "star_num": 0})
    for _ in range(4):
        rows.append({"retweet_num": 10, "comment_num": 0, "star_num": 0})
    df = pd.DataFrame(rows)

    captured: dict[str, object] = {}

    def fake_entropy_weights(frame: pd.DataFrame, columns):
        captured["rows"] = frame.index.tolist()
        captured["columns"] = tuple(columns)
        return {"retweet_num": 0.5, "comment_num": 0.3, "star_num": 0.2}

    monkeypatch.setattr(labeling_module, "_entropy_weights", fake_entropy_weights)
    labeled, weights, threshold = build_top5_labels(df)

    assert captured["columns"] == ("retweet_num", "comment_num", "star_num")
    assert captured["rows"] == list(range(96, 100))
    assert weights == {"retweet_num": 0.5, "comment_num": 0.3, "star_num": 0.2}

    assert "interaction_total" in labeled.columns
    assert "heat_score" in labeled.columns
    assert "heat_label" in labeled.columns
    assert "is_hot" in labeled.columns
    assert "new_weight_retweet" in labeled.columns
    assert "new_weight_comment" in labeled.columns
    assert "new_weight_star" in labeled.columns
    assert "new_heat_score" in labeled.columns
    assert "new_heat_label" in labeled.columns

    assert labeled["interaction_total"].tolist() == [0] * 94 + [5] * 2 + [10] * 4
    assert labeled["new_weight_retweet"].nunique() == 1
    assert labeled["new_weight_comment"].nunique() == 1
    assert labeled["new_weight_star"].nunique() == 1
    assert np.isclose(labeled["new_weight_retweet"].iloc[0], 0.5)
    assert np.isclose(labeled["new_weight_comment"].iloc[0], 0.3)
    assert np.isclose(labeled["new_weight_star"].iloc[0], 0.2)

    expected_score = np.array([0.0] * 94 + [2.5] * 2 + [5.0] * 4)
    assert np.allclose(labeled["new_heat_score"], expected_score)
    assert np.isclose(threshold, labeled["new_heat_score"].quantile(0.95))
    assert labeled["new_heat_label"].tolist() == [0] * 96 + [1] * 4


def test_build_top5_labels_legacy_outputs_match_build_labels(monkeypatch):
    build_top5_labels = getattr(labeling_module, "build_top5_labels", None)
    assert callable(build_top5_labels)

    df = pd.DataFrame(
        {
            "comment_num": [0, 1, 2, 3, 4],
            "star_num": [4, 3, 2, 1, 0],
            "retweet_num": [0, 0, 0, 0, 1],
        }
    )

    monkeypatch.setattr(labeling_module, "_entropy_weights", lambda frame, columns: {
        "comment_num": 0.5,
        "star_num": 0.3,
        "retweet_num": 0.2,
    })

    legacy_labeled, legacy_weights, legacy_threshold = build_labels(df)
    top5_labeled, top5_weights, top5_threshold = build_top5_labels(df)

    legacy_columns = ["comment_num", "star_num", "retweet_num", "heat_score", "heat_label", "is_hot"]
    assert top5_labeled.loc[:, legacy_columns].equals(legacy_labeled.loc[:, legacy_columns])
    assert top5_labeled.attrs["selection_quantile"] == legacy_labeled.attrs["selection_quantile"]
    assert top5_labeled.attrs["selection_threshold"] == legacy_labeled.attrs["selection_threshold"]
    assert top5_labeled.attrs["selection_subset_rows"] == legacy_labeled.attrs["selection_subset_rows"]
    assert top5_labeled.attrs["label_quantile"] == legacy_labeled.attrs["label_quantile"]
    assert top5_labeled.attrs["label_threshold"] == legacy_labeled.attrs["label_threshold"]
    assert top5_labeled["heat_score"].equals(legacy_labeled["heat_score"])
    assert top5_labeled["heat_label"].equals(legacy_labeled["heat_label"])
    assert top5_labeled["is_hot"].equals(legacy_labeled["is_hot"])
    assert top5_threshold == top5_labeled["new_heat_score"].quantile(0.95)


def test_build_top5_labels_rejects_value_column_overrides():
    build_top5_labels = getattr(labeling_module, "build_top5_labels", None)
    assert callable(build_top5_labels)

    df = pd.DataFrame(
        {
            "comment_num": [0, 1],
            "star_num": [1, 0],
            "retweet_num": [0, 1],
        }
    )

    with np.testing.assert_raises(ValueError):
        build_top5_labels(df, value_columns=("comment_num", "star_num", "retweet_num"))


def test_split_dataset_stratifies_hot_label():
    df = pd.DataFrame(
        {
            "content_all": [f"微博{i}" for i in range(10)],
            "is_hot": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            "star_num": list(range(10)),
        }
    )

    train_df, test_df = split_dataset(df, test_size=0.2, random_state=7)

    assert len(train_df) == 8
    assert len(test_df) == 2
    assert set(train_df["is_hot"].unique()) == {0, 1}
    assert set(test_df["is_hot"].unique()) == {0, 1}
