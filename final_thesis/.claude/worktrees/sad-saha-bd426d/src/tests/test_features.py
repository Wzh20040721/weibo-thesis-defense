import pandas as pd

import weibo_thesis.features as feature_module
from weibo_thesis.features import build_feature_sets


def test_build_feature_sets_returns_a_and_ab_matrices():
    df = pd.DataFrame(
        {
            "content_all": ["ai model breakthrough #AI#", "today discuss model and robot"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)

    assert feature_pack.vectorizer.max_features == 1000
    assert feature_pack.X_a.shape[0] == 2
    assert feature_pack.X_ab.shape[0] == 2
    assert feature_pack.X_ab.shape[1] > feature_pack.X_a.shape[1]
    assert feature_pack.feature_names_a[-3:] == [
        "meta__dayofweek",
        "meta__is_am",
        "meta__is_weekend",
    ]
    assert "meta__hour" not in feature_pack.feature_names_a
    assert "meta__text_length" not in feature_pack.feature_names_a
    assert "extra__text_length" in feature_pack.feature_names_ab
    assert "extra__is_holiday" in feature_pack.feature_names_ab
    assert "extra__sentence_count" in feature_pack.feature_names_ab
    assert "extra__avg_sentence_length" in feature_pack.feature_names_ab
    assert "extra__punctuation_count" in feature_pack.feature_names_ab
    assert "extra__punctuation_density" in feature_pack.feature_names_ab
    assert len(feature_pack.feature_names_a) == feature_pack.X_a.shape[1]
    assert len(feature_pack.feature_names_ab) == feature_pack.X_ab.shape[1]
    assert feature_pack.feature_names_a[0].startswith("tfidf__")
    assert feature_pack.feature_names_ab[-1] == "extra__is_holiday"
    assert any(name.startswith("tfidf__word__") for name in feature_pack.feature_names_a)
    assert not any(name.startswith("tfidf__char__") for name in feature_pack.feature_names_a)


def test_build_feature_sets_uses_word_only_tfidf_without_char_features(monkeypatch):
    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    df = pd.DataFrame(
        {
            "content_all": [
                " ".join(f"tok{i}" for i in range(60)),
                " ".join(f"tok{i}" for i in range(30, 120)),
            ],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    text_feature_names = [name for name in feature_pack.feature_names_a if name.startswith("tfidf__")]

    assert 0 < len(text_feature_names) <= 1000
    assert all(name.startswith("tfidf__word__") for name in text_feature_names)
    assert not any(name.startswith("tfidf__char__") for name in text_feature_names)


def test_filter_tokens_removes_low_value_terms_but_keeps_ai_terms():
    tokens = ["微博", "视频", "今天", "发布", "人工智能", "大模型", "机器人", "应用"]

    filtered = feature_module._filter_tokens(tokens)

    assert "微博" not in filtered
    assert "视频" not in filtered
    assert "今天" not in filtered
    assert "发布" not in filtered
    assert "人工智能" in filtered
    assert "大模型" in filtered
    assert "机器人" in filtered


def test_default_vectorizer_uses_requested_large_tfidf_config():
    vectorizer = feature_module._default_vectorizer()

    assert vectorizer.max_features == 1000
    assert vectorizer.min_df == 50
    assert vectorizer.max_df == 0.9
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.sublinear_tf is True


def test_build_feature_sets_uses_effective_vectorizer_config_on_small_dataframe(monkeypatch):
    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    df = pd.DataFrame(
        {
            "content_all": ["人工智能 模型 发展", "机器人 模型 创新"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    fitted = feature_pack.vectorizer.word_vectorizer

    assert fitted is not None
    assert fitted.token_pattern is None
    assert fitted.sublinear_tf is True
    assert fitted.max_features == 1000
    assert fitted.min_df == 1
    assert fitted.max_df == 0.9


def test_build_feature_sets_filters_platform_tokens_from_word_features(monkeypatch):
    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    df = pd.DataFrame(
        {
            "content_all": [
                "微博 视频 发布 人工智能 大模型",
                "微博 超话 机器人 模型 应用",
            ],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    names = [name for name in feature_pack.feature_names_a if name.startswith("tfidf__word__")]

    assert "tfidf__word__微博" not in names
    assert "tfidf__word__视频" not in names
    assert not any(name.endswith("人工智能") for name in names)
    assert any(name.endswith("机器人") for name in names)


def test_export_vocabulary_review_writes_current_word_list(monkeypatch, tmp_path):
    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    df = pd.DataFrame(
        {
            "content_all": [
                "人工智能 大模型 机器人 算法 平台词",
                "人工智能 模型 机器人 应用 发布",
            ],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    output_path = tmp_path / "vocab_review.csv"

    written = feature_module.export_vocabulary_review(feature_pack.vectorizer, output_path)
    vocab_df = pd.read_csv(written)

    assert written == output_path
    assert list(vocab_df.columns) == ["term"]
    assert "大模型" in vocab_df["term"].tolist()
    assert "算法" in vocab_df["term"].tolist()


def test_run_iterative_vocabulary_review_keeps_each_version(monkeypatch, tmp_path):
    monkeypatch.setattr(feature_module.jieba, "lcut", lambda text: text.split())
    text_series = pd.Series(
        [
            "人工智能 平台词 机器人 算法",
            "人工智能 平台词 大模型 应用",
            "机器人 大模型 算法 场景",
        ]
    )

    def fake_review(terms):
        return ["平台词"] if "平台词" in terms else []

    iterations = feature_module.run_iterative_vocabulary_review(
        text_series,
        output_dir=tmp_path,
        max_features=5,
        max_rounds=3,
        reviewer=fake_review,
    )

    assert len(iterations) == 2
    assert iterations[0]["removed_terms"] == ["平台词"]
    assert iterations[1]["removed_terms"] == []
    assert (tmp_path / "iteration_01_vocabulary.csv").exists()
    assert (tmp_path / "iteration_02_vocabulary.csv").exists()
    assert (tmp_path / "iteration_summary.json").exists()


def test_build_feature_sets_tokenizes_each_row_once(monkeypatch):
    calls: list[str] = []

    def fake_lcut(text: str):
        calls.append(text)
        return text.split()

    monkeypatch.setattr(feature_module.jieba, "lcut", fake_lcut)
    df = pd.DataFrame(
        {
            "content_all": ["topic one topic two", "topic three topic four"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    build_feature_sets(df, fit=True)

    assert calls == df["content_all"].tolist()


def test_build_feature_sets_marks_legal_holidays():
    df = pd.DataFrame(
        {
            "content_all": ["holiday cheer", "work as usual"],
            "publish_time": ["2024-10-01 09:00:00", "2024-10-08 09:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    holiday_index = feature_pack.feature_names_ab.index("extra__is_holiday")

    assert feature_pack.X_ab[0, holiday_index] == 1
    assert feature_pack.X_ab[1, holiday_index] == 0


def test_build_feature_sets_can_append_sentiment_features(monkeypatch):
    df = pd.DataFrame(
        {
            "content_all": ["sentiment one", "sentiment two"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
            "mid": ["m1", "m2"],
        }
    )

    def fake_sentiment_frame(input_df, **kwargs):
        return pd.DataFrame(
            {
                "sentiment_score": [0.1, 0.2],
                "sentiment_index_daily": [0.3, 0.4],
                "sentiment_index_monthly_mean": [0.35, 0.45],
            },
            index=input_df.index,
        )

    monkeypatch.setattr("weibo_thesis.features._sentiment_feature_frame", fake_sentiment_frame)

    feature_pack = build_feature_sets(df, fit=True, build_d=True)

    assert feature_pack.X_d is not None
    assert feature_pack.feature_names_d
    assert feature_pack.X_d.shape[0] == 2
    assert len(feature_pack.feature_names_d) == feature_pack.X_d.shape[1]
    assert [name for name in feature_pack.feature_names_d if name.startswith("d__sentiment_")] == [
        "d__sentiment_score",
        "d__sentiment_index_daily",
        "d__sentiment_index_monthly_mean",
    ]


def test_build_feature_sets_adds_sentence_and_punctuation_features():
    df = pd.DataFrame(
        {
            "content_all": ["First sentence. Second sentence! Third sentence?", "Single sentence text"],
            "publish_time": ["2024-10-01 09:00:00", "2024-10-08 09:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    feature_pack = build_feature_sets(df, fit=True)
    names = feature_pack.feature_names_ab
    sentence_index = names.index("extra__sentence_count")
    avg_sentence_index = names.index("extra__avg_sentence_length")
    punctuation_index = names.index("extra__punctuation_count")
    density_index = names.index("extra__punctuation_density")

    assert feature_pack.X_ab[0, sentence_index] > feature_pack.X_ab[1, sentence_index]
    assert feature_pack.X_ab[0, punctuation_index] > feature_pack.X_ab[1, punctuation_index]
    assert feature_pack.X_ab[0, density_index] > feature_pack.X_ab[1, density_index]
    assert feature_pack.X_ab[0, avg_sentence_index] < feature_pack.X_ab[1, avg_sentence_index]


def test_build_feature_sets_reuses_disk_cache_for_same_dataframe(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_lcut(text: str):
        calls.append(text)
        return text.split()

    monkeypatch.setattr(feature_module.jieba, "lcut", fake_lcut)
    df = pd.DataFrame(
        {
            "content_all": ["topic one topic two", "topic three topic four"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    first = build_feature_sets(df, fit=True, cache_dir=tmp_path)
    second = build_feature_sets(df, fit=True, cache_dir=tmp_path)

    assert calls == df["content_all"].tolist()
    assert first.X_a.shape == second.X_a.shape
    assert first.X_ab.shape == second.X_ab.shape
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "feature_pack.joblib",
        "metadata.json",
    ]


def test_build_feature_sets_invalidates_disk_cache_when_dataframe_changes(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_lcut(text: str):
        calls.append(text)
        return text.split()

    monkeypatch.setattr(feature_module.jieba, "lcut", fake_lcut)
    cache_dir = tmp_path / "feature-cache"
    base_df = pd.DataFrame(
        {
            "content_all": ["topic one topic two", "topic three topic four"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )
    changed_df = base_df.copy()
    changed_df.loc[1, "content_all"] = "topic three topic five"

    build_feature_sets(base_df, fit=True, cache_dir=cache_dir)
    build_feature_sets(changed_df, fit=True, cache_dir=cache_dir)

    assert calls == base_df["content_all"].tolist() + changed_df["content_all"].tolist()


def test_build_feature_sets_uses_named_child_cache_directory(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_lcut(text: str):
        calls.append(text)
        return text.split()

    monkeypatch.setattr(feature_module.jieba, "lcut", fake_lcut)
    df = pd.DataFrame(
        {
            "content_all": ["topic one topic two", "topic three topic four"],
            "publish_time": ["2024-10-01 10:00:00", "2024-10-08 21:00:00"],
            "date": ["2024-10-01", "2024-10-08"],
        }
    )

    build_feature_sets(df, fit=True, cache_dir=tmp_path, cache_key="train")
    build_feature_sets(df, fit=True, cache_dir=tmp_path, cache_key="train")

    assert calls == df["content_all"].tolist()
    assert (tmp_path / "train" / "feature_pack.joblib").exists()
    assert (tmp_path / "train" / "metadata.json").exists()
