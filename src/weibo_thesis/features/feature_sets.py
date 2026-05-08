"""Complete Feature Set Construction for Original Models A-H.

This module re-implements the original build_feature_sets() logic
in a structured way to support Feature A, AB, D, PACK, and AB+T.

Feature Sets:
- Feature A: TF-IDF + base meta features (dayofweek, is_am, is_weekend)
- Feature AB: Feature A + extra text features (16 handcrafted features)
- Feature AB+T: Feature AB + LDA topic features (semantic representation)
- Feature D: Feature AB + sentiment + SVD + time interactions
- PACK: Full feature set (same as D in current implementation)
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jieba
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .base import FeatureResult
from .tfidf_features import is_low_value_tfidf_token, normalize_tfidf_token

# ============================================================================
# Constants (from original features.py)
# ============================================================================

AI_TERMS = [
    "人工智能", "AI", "AIGC", "AGI", "ChatGPT", "GPT", "GPT-4", "GPT-5",
    "DeepSeek", "Claude", "Gemini", "Sora", "大模型", "语言模型", "多模态",
    "生成式", "生成式AI", "智能体", "Agent", "具身智能", "机器学习", "深度学习",
    "神经网络", "强化学习", "监督学习", "无监督学习", "训练", "推理", "微调",
    "蒸馏", "预训练", "提示词", "Prompt", "RAG", "向量数据库", "算法", "算力",
    "模型", "参数", "数据集", "开源", "闭源", "机器人", "自动驾驶", "智能驾驶",
    "无人驾驶", "语音识别", "图像识别", "计算机视觉", "自然语言处理", "NLP",
]
POSITIVE_HINTS = [
    "突破", "领先", "创新", "升级", "提升", "加速", "赋能", "重磅", "发布",
    "开源", "落地", "高效", "优秀", "强大", "震撼", "惊艳", "利好", "增长",
    "机会", "红利", "爆发", "成功", "首个", "首次", "冠军", "最佳", "免费",
    "好用", "推荐",
]
NEGATIVE_HINTS = [
    "风险", "担忧", "焦虑", "失业", "替代", "冲击", "监管", "隐私", "安全",
    "泄露", "造假", "幻觉", "错误", "争议", "下滑", "亏损", "裁员", "泡沫",
    "崩盘", "封禁", "诉讼", "侵权", "危机", "危险", "失败", "警惕", "质疑",
]
SENTENCE_DELIMITERS = r"[。！？!?；;\n]"
PUNCTUATION_PATTERN = r"[，。！？；：,.!?;:、…—·（）()\[\]【】《》'\"]"
PURE_DIGIT_PATTERN = re.compile(r"^\d+(?:\.\d+)?$")

# Base meta features (time features used in Feature A)
BASE_FEATURE_COLUMNS = ["dayofweek", "is_am", "is_weekend"]

# Extra text features (16 features added in Feature AB)
EXTRA_FEATURE_COLUMNS = [
    "text_length",
    "question_count",
    "exclaim_count",
    "sentence_count",
    "avg_sentence_length",
    "punctuation_count",
    "punctuation_density",
    "has_link",
    "mention_count",
    "topic_count",
    "digit_count",
    "token_count",
    "type_token_ratio",
    "ai_term_count",
    "positive_hint_count",
    "negative_hint_count",
]

# Sentiment features
SENTIMENT_FEATURE_COLUMNS = [
    "sentiment_score",
    "sentiment_index_daily",
    "sentiment_index_monthly_mean",
]

# TF-IDF parameters (from original)
WORD_TEXT_MAX_FEATURES = 1000
WORD_TEXT_MIN_DF = 50
WORD_TEXT_MAX_DF = 0.9
TEXT_SVD_COMPONENTS = 20

# Query keyword stopwords for TF-IDF
TFIDF_QUERY_KEYWORD_STOPWORDS: set[str] = {"人工智能"}

# Low value tokens to filter
LOW_VALUE_TOKEN_SET = {
    "微博", "博文", "视频", "超话", "热搜", "话题", "网页链接", "链接",
    "全文", "展开", "发布", "转发", "评论", "点赞", "置顶", "分享",
    "直播", "推荐", "关注", "粉丝", "正文", "内容", "客户端", "来自",
    "今天", "今日", "刚刚", "刚才", "一下", "一个", "一些", "这个",
    "那个", "我们", "你们", "他们",
}

# AI token whitelist
AI_TOKEN_WHITELIST = {
    "ai", "aigc", "agi", "agent", "chatgpt", "deepseek", "gpt", "gpt-4",
    "gpt-5", "llm", "claude", "gemini", "sora", "prompt", "rag", "nlp",
    "人工智能", "大模型", "多模态", "机器人", "智能", "智能体",
    "机器学习", "深度学习", "神经网络", "模型", "算法", "算力", "生成式",
    "生成式AI", "自动驾驶", "智能驾驶", "无人驾驶", "自然语言处理",
}

# AI topic exclusion terms (topics with these terms are excluded)
AI_TOPIC_EXCLUDE_TERMS = {
    "人工智能", "ai", "大模型", "机器人", "算法", "智能",
    "chatgpt", "gpt", "deepseek", "llm", "aigc", "agent",
    "多模态", "智能体", "机器学习", "算力", "生成式", "自动驾驶",
}


# ============================================================================
# Text Processing Utilities
# ============================================================================

def _safe_text(value: object) -> str:
    """Convert value to safe text string."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value)


def _tokenize_text(text: str) -> list[str]:
    """Tokenize text using jieba."""
    tokens = jieba.lcut(text)
    # Filter low-value tokens
    filtered = []
    for token in tokens:
        if is_low_value_tfidf_token(token):
            continue
        filtered.append(normalize_tfidf_token(token))
    return filtered


def _prefilter_token_lists(raw_text: pd.Series) -> pd.Series:
    """Prefilter tokens for TF-IDF input."""
    lowered_stopwords = {word.lower() for word in TFIDF_QUERY_KEYWORD_STOPWORDS}

    def filter_tokens(text: str) -> list[str]:
        tokens = _tokenize_text(text)
        return [
            t for t in tokens
            if t not in TFIDF_QUERY_KEYWORD_STOPWORDS
            and t.lower() not in lowered_stopwords
        ]

    return raw_text.map(filter_tokens)


def _build_tfidf_vectorizer(
        max_features: int = WORD_TEXT_MAX_FEATURES,
        min_df: int = WORD_TEXT_MIN_DF,
        max_df: float = WORD_TEXT_MAX_DF,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        document_count: int = 1000,
    ) -> TfidfVectorizer:
        """Create TF-IDF vectorizer with default parameters."""
        # Adjust min_df for small datasets
        effective_min_df = min_df if document_count >= min_df else 1
        return TfidfVectorizer(
            tokenizer=lambda x: x.split(),
            token_pattern=None,
            lowercase=False,
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=effective_min_df,
            max_df=max_df,
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=sublinear_tf,
        )


# ============================================================================
# Feature Set Builder
# ============================================================================

@dataclass
class FeatureSetResult:
    """Result of building a feature set."""
    X_a: sparse.csr_matrix
    X_ab: sparse.csr_matrix
    X_abt: sparse.csr_matrix | None = None
    X_d: sparse.csr_matrix | None = None
    vectorizer: TfidfVectorizer | None = None
    svd_model: TruncatedSVD | None = None
    extra_feature_names: list[str] = field(default_factory=list)
    feature_names_a: list[str] = field(default_factory=list)
    feature_names_ab: list[str] = field(default_factory=list)
    feature_names_abt: list[str] | None = None
    feature_names_d: list[str] | None = None
    meta_column_names: list[str] = field(default_factory=list)
    extra_column_names: list[str] = field(default_factory=list)
    topic_feature_names: list[str] = field(default_factory=list)


class FeatureSetBuilder:
    """Builder for constructing feature sets A, AB, AB+T, D, PACK.

    This class re-implements the original build_feature_sets() logic
    in a structured, configurable way.
    """

    def __init__(
        self,
        max_features: int = WORD_TEXT_MAX_FEATURES,
        min_df: int = WORD_TEXT_MIN_DF,
        max_df: float = WORD_TEXT_MAX_DF,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        svd_components: int = TEXT_SVD_COMPONENTS,
        sentiment_dir: Path | None = None,
        topic_n_topics: int = 15,
        topic_max_features: int = 3000,
        topic_min_df: int = 30,
        topic_max_df: float = 0.85,
        topic_enabled: bool = False,
    ):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.svd_components = svd_components
        self.sentiment_dir = sentiment_dir
        self.topic_n_topics = topic_n_topics
        self.topic_max_features = topic_max_features
        self.topic_min_df = topic_min_df
        self.topic_max_df = topic_max_df
        self.topic_enabled = topic_enabled

        self._vectorizer: TfidfVectorizer | None = None
        self._svd_model: TruncatedSVD | None = None
        self._lda_model: LatentDirichletAllocation | None = None
        self._count_vectorizer: CountVectorizer | None = None
        self._sentiment_cache: dict[int, float] | None = None
        self._daily_sentiment: pd.DataFrame | None = None
        self._topic_words: list[list[str]] | None = None
        self._ai_topic_indices: set[int] = field(default_factory=set)

    def build(
        self,
        df: pd.DataFrame,
        fit: bool = True,
        vectorizer: TfidfVectorizer | None = None,
        svd_model: TruncatedSVD | None = None,
        feature_sets: list[str] | None = None,
    ) -> FeatureSetResult:
        """Build all requested feature sets.

        Args:
            df: Input DataFrame
            fit: Whether to fit transformers
            vectorizer: Pre-fitted TF-IDF vectorizer (for transform-only)
            svd_model: Pre-fitted SVD model (for transform-only)
            feature_sets: List of feature sets to build ("A", "AB", "AB+T", "D", "PACK")
                         If None, builds all sets.

        Returns:
            FeatureSetResult with all requested feature matrices
        """
        if feature_sets is None:
            feature_sets = ["A", "AB", "D"]

        # Prepare text data
        raw_text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(_safe_text)

        # Tokenize once for all features
        base_token_lists = _prefilter_token_lists(raw_text)
        text_for_features = pd.Series((" ".join(tokens) for tokens in base_token_lists), index=df.index)
        text_for_tfidf = pd.Series(
            (" ".join(tokens) for tokens in base_token_lists),
            index=df.index,
        )

        # Build or use provided vectorizer
        if fit:
            self._vectorizer = vectorizer or _build_tfidf_vectorizer(
                max_features=self.max_features,
                min_df=self.min_df,
                max_df=self.max_df,
                ngram_range=self.ngram_range,
                sublinear_tf=self.sublinear_tf,
                document_count=len(text_for_tfidf),
            )
            X_text = self._vectorizer.fit_transform(text_for_tfidf)
        else:
            if vectorizer is None:
                raise ValueError("vectorizer must be provided when fit=False")
            self._vectorizer = vectorizer
            X_text = self._vectorizer.transform(text_for_tfidf)

        # Build extra features (used for AB and D)
        extra_features = self._build_extra_features(df, raw_text, text_for_features)

        # Build base meta features (used for A and AB)
        base_features = self._build_base_features(df)

        # Build Feature A: TF-IDF + base meta
        X_a = sparse.hstack([X_text, base_features], format="csr")
        feature_names_a = self._get_tfidf_feature_names() + [f"meta__{col}" for col in BASE_FEATURE_COLUMNS]

        # Build Feature AB: TF-IDF + base meta + extra features
        X_ab = sparse.hstack([X_text, base_features, extra_features], format="csr")
        feature_names_ab = (
            feature_names_a
            + [f"extra__{col}" for col in EXTRA_FEATURE_COLUMNS]
        )

        # Build Feature AB+T if requested
        X_abt = None
        feature_names_abt = None
        topic_feature_names = []
        if "AB+T" in feature_sets and self.topic_enabled:
            X_abt, feature_names_abt, topic_feature_names = self._build_feature_abt(
                df, raw_text, X_ab, fit
            )

        # Build Feature D if requested
        X_d = None
        feature_names_d = None
        if "D" in feature_sets or "PACK" in feature_sets:
            X_d, feature_names_d = self._build_feature_d(df, X_text, X_ab, extra_features, fit, svd_model)

        return FeatureSetResult(
            X_a=X_a,
            X_ab=X_ab,
            X_abt=X_abt,
            X_d=X_d,
            vectorizer=self._vectorizer,
            svd_model=self._svd_model,
            extra_feature_names=list(BASE_FEATURE_COLUMNS) + EXTRA_FEATURE_COLUMNS,
            feature_names_a=feature_names_a,
            feature_names_ab=feature_names_ab,
            feature_names_abt=feature_names_abt,
            feature_names_d=feature_names_d,
            meta_column_names=list(BASE_FEATURE_COLUMNS),
            extra_column_names=EXTRA_FEATURE_COLUMNS,
            topic_feature_names=topic_feature_names,
        )

    def _build_base_features(self, df: pd.DataFrame) -> sparse.csr_matrix:
        """Build base meta features (dayofweek, is_am, is_weekend)."""
        features = pd.DataFrame(index=df.index)

        # dayofweek
        if "dayofweek" in df.columns:
            features["dayofweek"] = pd.to_numeric(df["dayofweek"], errors="coerce").fillna(0)
        else:
            publish_time = pd.to_datetime(df.get("publish_time", pd.Series(pd.NaT, index=df.index)), errors="coerce")
            features["dayofweek"] = publish_time.dt.dayofweek.fillna(0)

        # is_am
        if "is_am" in df.columns:
            features["is_am"] = pd.to_numeric(df["is_am"], errors="coerce").fillna(0)
        else:
            hour = pd.to_numeric(df.get("hour", pd.Series(12, index=df.index)), errors="coerce")
            features["is_am"] = (hour < 12).astype(float)

        # is_weekend
        if "is_weekend" in df.columns:
            features["is_weekend"] = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(0)
        else:
            features["is_weekend"] = features["dayofweek"].isin([5, 6]).astype(float)

        return sparse.csr_matrix(features.to_numpy(dtype=float))

    def _build_extra_features(
        self,
        df: pd.DataFrame,
        raw_text: pd.Series,
        tokenized_text: pd.Series,
    ) -> sparse.csr_matrix:
        """Build extra text features (16 handcrafted features)."""
        features = pd.DataFrame(index=df.index)

        # Text length
        features["text_length"] = raw_text.str.len().astype(float)

        # Question count
        features["question_count"] = raw_text.str.count(r"\?") + raw_text.str.count("？")

        # Exclamation count
        features["exclaim_count"] = raw_text.str.count(r"!") + raw_text.str.count("！")

        # Sentence count
        sentence_counts = raw_text.str.count(SENTENCE_DELIMITERS)
        features["sentence_count"] = sentence_counts.add(1).clip(lower=1).astype(float)

        # Average sentence length
        features["avg_sentence_length"] = (
            features["text_length"] / features["sentence_count"].replace(0, 1.0)
        )

        # Punctuation count
        features["punctuation_count"] = raw_text.str.count(PUNCTUATION_PATTERN).astype(float)

        # Punctuation density
        features["punctuation_density"] = (
            features["punctuation_count"] / features["text_length"].replace(0, 1.0)
        )

        # Has link
        features["has_link"] = raw_text.str.contains(r"https?://|网页链接", regex=True).fillna(False).astype(int)

        # Mention count
        features["mention_count"] = raw_text.str.count(r"@")

        # Topic count
        features["topic_count"] = raw_text.str.count(r"#").floordiv(2)

        # Digit count
        features["digit_count"] = raw_text.str.count(r"\d")

        # Token count
        token_lists = tokenized_text.str.split()
        features["token_count"] = token_lists.map(len)

        # Type-token ratio
        features["type_token_ratio"] = token_lists.map(
            lambda tokens: len(set(tokens)) / len(tokens) if tokens else 0.0
        )

        # AI term count
        features["ai_term_count"] = raw_text.map(
            lambda value: sum(1 for term in AI_TERMS if term in value)
        )

        # Positive hint count
        features["positive_hint_count"] = raw_text.map(
            lambda value: sum(1 for term in POSITIVE_HINTS if term in value)
        )

        # Negative hint count
        features["negative_hint_count"] = raw_text.map(
            lambda value: sum(1 for term in NEGATIVE_HINTS if term in value)
        )

        return sparse.csr_matrix(features[EXTRA_FEATURE_COLUMNS].to_numpy(dtype=float))

    def _build_feature_abt(
        self,
        df: pd.DataFrame,
        raw_text: pd.Series,
        X_ab: sparse.csr_matrix,
        fit: bool,
    ) -> tuple[sparse.csr_matrix, list[str], list[str]]:
        """Build Feature AB+T: AB + LDA topic features.

        Returns:
            Tuple of (feature_matrix, feature_names, topic_feature_names)
        """
        topic_features, topic_names, self._topic_words, self._ai_topic_indices = self._build_topic_features(
            df, raw_text, fit
        )

        X_abt = sparse.hstack([X_ab, topic_features], format="csr")
        feature_names_abt = topic_names

        return X_abt, feature_names_abt, topic_names

    def _build_topic_features(
        self,
        df: pd.DataFrame,
        raw_text: pd.Series,
        fit: bool,
    ) -> tuple[sparse.csr_matrix, list[str], list[list[str]], set[int]]:
        """Build LDA topic features.

        Args:
            df: Input DataFrame
            raw_text: Preprocessed text series
            fit: Whether to fit LDA model

        Returns:
            Tuple of (topic_matrix, feature_names, topic_words, ai_topic_indices)
        """
        text_for_lda = raw_text.map(lambda t: " ".join(_tokenize_text(t)))

        if fit:
            self._count_vectorizer = CountVectorizer(
                max_features=self.topic_max_features,
                min_df=self.topic_min_df,
                max_df=self.topic_max_df,
                token_pattern=r"(?u)\b\w+\b",
            )
            doc_term_matrix = self._count_vectorizer.fit_transform(text_for_lda)

            effective_n_topics = min(
                self.topic_n_topics,
                doc_term_matrix.shape[1] - 1,
                100
            )
            if effective_n_topics < 2:
                return (
                    sparse.csr_matrix((len(df), 0)),
                    [],
                    [],
                    set(),
                )

            self._lda_model = LatentDirichletAllocation(
                n_components=effective_n_topics,
                random_state=42,
                max_iter=20,
                learning_method="online",
                learning_offset=50.0,
                n_jobs=-1,
            )
            topic_distribution = self._lda_model.fit_transform(doc_term_matrix)

            feature_names = self._count_vectorizer.get_feature_names_out()
            topic_words = []
            ai_topic_indices = set()

            for topic_idx in range(effective_n_topics):
                topic = self._lda_model.components_[topic_idx]
                top_word_indices = topic.argsort()[:-11:-1]
                topic_terms = [feature_names[i] for i in top_word_indices]
                topic_words.append(topic_terms)

                ai_count = sum(1 for word in topic_terms[:10] if word in AI_TOPIC_EXCLUDE_TERMS)
                if ai_count >= 3:
                    ai_topic_indices.add(topic_idx)
        else:
            if self._count_vectorizer is None or self._lda_model is None:
                raise ValueError("LDA model must be fitted first (fit=True)")
            doc_term_matrix = self._count_vectorizer.transform(text_for_lda)
            topic_distribution = self._lda_model.transform(doc_term_matrix)

        topic_matrix_list = []
        topic_names_list = []
        ai_topic_indices = getattr(self, '_ai_topic_indices', set())

        for topic_idx in range(topic_distribution.shape[1]):
            if topic_idx in ai_topic_indices:
                continue
            topic_matrix_list.append(topic_distribution[:, topic_idx])
            if topic_words := getattr(self, '_topic_words', None):
                label = "_".join(topic_words[topic_idx][:3])
                if len(label) > 25:
                    label = label[:22] + "..."
            else:
                label = f"topic{topic_idx}"
            topic_names_list.append(f"topic__{label}")

        if not topic_matrix_list:
            return (
                sparse.csr_matrix((len(df), 0)),
                [],
                [],
                ai_topic_indices,
            )

        topic_matrix = np.column_stack(topic_matrix_list)

        top_topic_idx = np.argmax(topic_distribution, axis=1)
        topic_entropy = -np.sum(
            topic_distribution * np.log(topic_distribution + 1e-10),
            axis=1
        )

        final_matrix = np.column_stack([topic_matrix, top_topic_idx, topic_entropy])
        final_names = topic_names_list + ["topic__top_topic_idx", "topic__entropy"]

        return (
            sparse.csr_matrix(final_matrix.astype(float)),
            final_names,
            getattr(self, '_topic_words', []),
            ai_topic_indices,
        )

    def _build_feature_d(
        self,
        df: pd.DataFrame,
        X_text: sparse.csr_matrix,
        X_ab: sparse.csr_matrix,
        extra_features: sparse.csr_matrix,
        fit: bool,
        svd_model: TruncatedSVD | None,
    ) -> tuple[sparse.csr_matrix, list[str]]:
        """Build Feature D: AB + sentiment + SVD + time interactions."""
        # Build sentiment features
        sentiment_features = self._build_sentiment_features(df)
        sentiment_matrix = sparse.csr_matrix(sentiment_features[SENTIMENT_FEATURE_COLUMNS].to_numpy(dtype=float))

        # Build time interaction features
        time_interactions, time_interaction_names = self._build_time_interactions(df)

        # Build SVD features
        svd_matrix, svd_names, self._svd_model = self._build_svd_features(
            X_text, fit, svd_model
        )

        # Build SVD x time interaction features
        svd_time_matrix, svd_time_names = self._build_svd_time_interactions(df, svd_matrix)

        # Concatenate all features for D
        X_d = sparse.hstack(
            [
                X_ab,
                sentiment_matrix,
                time_interactions,
                svd_matrix,
                svd_time_matrix,
            ],
            format="csr",
        )

        # Build feature names for D
        feature_names_ab = [f"extra__{col}" for col in EXTRA_FEATURE_COLUMNS]
        base_names = [f"meta__{col}" for col in BASE_FEATURE_COLUMNS]
        extra_names = [f"extra__{col}" for col in EXTRA_FEATURE_COLUMNS]
        sentiment_names = [f"sentiment__{col}" for col in SENTIMENT_FEATURE_COLUMNS]

        feature_names_d = (
            self._get_tfidf_feature_names()
            + base_names
            + extra_names
            + sentiment_names
            + time_interaction_names
            + svd_names
            + svd_time_names
        )

        return X_d, feature_names_d

    def _build_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build sentiment features from pre-computed sentiment data."""
        features = pd.DataFrame(index=df.index)

        # Load sentiment data if not cached
        if self._sentiment_cache is None:
            self._sentiment_cache = self._load_sentiment_by_mid()

        # Sentiment score by mid
        mids = pd.to_numeric(df.get("mid", pd.Series([pd.NA] * len(df), index=df.index)), errors="coerce")
        numeric_mids = mids.round().astype("Int64")
        features["sentiment_score"] = numeric_mids.map(self._sentiment_cache).astype(float)

        # Daily and monthly sentiment indices
        daily = self._load_daily_sentiment()
        if daily.empty:
            features["sentiment_index_daily"] = np.nan
            features["sentiment_index_monthly_mean"] = np.nan
        else:
            date_series = df.get("date")
            if date_series is None:
                publish_time = pd.to_datetime(df.get("publish_time", pd.Series(pd.NaT, index=df.index)), errors="coerce")
                date_series = publish_time.dt.strftime("%Y-%m-%d")
            date_series = date_series.fillna("").astype(str)

            daily_map = dict(zip(daily["date"], daily["sentiment_index_daily"]))
            monthly_map = dict(zip(daily["date"], daily["sentiment_index_monthly_mean"]))
            features["sentiment_index_daily"] = date_series.map(daily_map).astype(float)
            features["sentiment_index_monthly_mean"] = date_series.map(monthly_map).astype(float)

        # Fill NaN with column mean
        for col in SENTIMENT_FEATURE_COLUMNS:
            if features[col].isna().any():
                mean_val = features[col].mean()
                if np.isnan(mean_val):
                    mean_val = 0.0
                features[col] = features[col].fillna(mean_val)

        return features

    def _load_sentiment_by_mid(self) -> dict[int, float]:
        """Load sentiment scores by mid from Excel files."""
        mapping: dict[int, float] = {}

        if self.sentiment_dir is None:
            return mapping

        sentiment_dir = Path(self.sentiment_dir) / "中文微博情感分析结果（非日度）"
        if not sentiment_dir.exists():
            return mapping

        for path in sorted(sentiment_dir.glob("*.xlsx")):
            try:
                df_sent = pd.read_excel(path, engine="openpyxl")
            except Exception:
                continue

            if "mid" in df_sent.columns and "情感分数" in df_sent.columns:
                mids = pd.to_numeric(df_sent["mid"], errors="coerce").round().astype("Int64")
                scores = pd.to_numeric(df_sent["情感分数"], errors="coerce")
                for mid_val, score_val in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
                    if pd.isna(mid_val) or pd.isna(score_val):
                        continue
                    mapping[int(mid_val)] = float(score_val)

        return mapping

    def _load_daily_sentiment(self) -> pd.DataFrame:
        """Load daily sentiment index from CSV."""
        if self._daily_sentiment is not None:
            return self._daily_sentiment

        if self.sentiment_dir is None:
            return pd.DataFrame(columns=["date", "sentiment_index_daily", "sentiment_index_monthly_mean"])

        daily_file = Path(self.sentiment_dir) / "中文微博日度情感分析结果" / "日度情感分析_总体结果.csv"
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

    def _build_time_interactions(self, df: pd.DataFrame) -> tuple[sparse.csr_matrix, list[str]]:
        """Build time interaction features."""
        default_series = pd.Series([0.0] * len(df), index=df.index)
        is_am = pd.to_numeric(df.get("is_am", default_series), errors="coerce").fillna(0).to_numpy(dtype=float)
        is_weekend = pd.to_numeric(df.get("is_weekend", default_series), errors="coerce").fillna(0).to_numpy(dtype=float)
        is_holiday = pd.to_numeric(df.get("is_holiday", default_series), errors="coerce").fillna(0).to_numpy(dtype=float)

        interactions = np.column_stack([
            is_am * is_weekend,
            is_am * is_holiday,
            is_weekend * is_holiday,
            is_am * is_weekend * is_holiday,
        ]).astype(float)

        names = [
            "d__is_am_x_is_weekend",
            "d__is_am_x_is_holiday",
            "d__is_weekend_x_is_holiday",
            "d__is_am_x_is_weekend_x_is_holiday",
        ]

        return sparse.csr_matrix(interactions), names

    def _build_svd_features(
        self,
        X_text: sparse.csr_matrix,
        fit: bool,
        svd_model: TruncatedSVD | None,
    ) -> tuple[sparse.csr_matrix, list[str], TruncatedSVD | None]:
        """Build SVD features from TF-IDF matrix."""
        if fit:
            n_components = min(
                self.svd_components,
                X_text.shape[1] - 1,
                X_text.shape[0] - 1,
            )
            if n_components < 1:
                return sparse.csr_matrix((X_text.shape[0], 0)), [], None
            self._svd_model = TruncatedSVD(n_components=n_components, random_state=42)
            svd_components = self._svd_model.fit_transform(X_text)
        else:
            if svd_model is None:
                raise ValueError("svd_model must be provided when fit=False")
            self._svd_model = svd_model
            svd_components = svd_model.transform(X_text)

        svd_names = [f"svd__pc{i:02d}" for i in range(1, svd_components.shape[1] + 1)]
        return sparse.csr_matrix(svd_components), svd_names, self._svd_model

    def _build_svd_time_interactions(
        self,
        df: pd.DataFrame,
        svd_matrix: sparse.csr_matrix,
    ) -> tuple[sparse.csr_matrix, list[str]]:
        """Build SVD x time interaction features."""
        if svd_matrix.shape[1] == 0:
            return sparse.csr_matrix((df.shape[0], 0)), []

        default_series = pd.Series([0.0] * len(df), index=df.index)
        is_am = pd.to_numeric(df.get("is_am", default_series), errors="coerce").fillna(0).to_numpy()
        is_weekend = pd.to_numeric(df.get("is_weekend", default_series), errors="coerce").fillna(0).to_numpy()
        is_holiday = pd.to_numeric(df.get("is_holiday", default_series), errors="coerce").fillna(0).to_numpy()

        blocks = []
        names = []

        for time_name, time_vector in [
            ("is_am", is_am),
            ("is_weekend", is_weekend),
            ("is_holiday", is_holiday),
        ]:
            svd_dense = svd_matrix.toarray() if sparse.issparse(svd_matrix) else svd_matrix
            interaction = svd_dense * time_vector.reshape(-1, 1)
            blocks.append(interaction)
            names.extend([
                f"svd_x_time__pc{i:02d}_x_{time_name}"
                for i in range(1, svd_dense.shape[1] + 1)
            ])

        result = np.hstack(blocks).astype(float)
        return sparse.csr_matrix(result), names

    def _get_tfidf_feature_names(self) -> list[str]:
        """Get TF-IDF feature names."""
        if self._vectorizer is None:
            return []
        return [f"tfidf__{name}" for name in self._vectorizer.get_feature_names_out()]


# ============================================================================
# Convenience Functions
# ============================================================================

def build_feature_sets_v2(
    df: pd.DataFrame,
    fit: bool = True,
    vectorizer: TfidfVectorizer | None = None,
    svd_model: TruncatedSVD | None = None,
    feature_sets: list[str] | None = None,
    sentiment_dir: Path | None = None,
    max_features: int = WORD_TEXT_MAX_FEATURES,
    topic_enabled: bool = False,
    topic_n_topics: int = 15,
    topic_max_features: int = 3000,
) -> FeatureSetResult:
    """Convenience function to build feature sets.

    Args:
        df: Input DataFrame
        fit: Whether to fit transformers
        vectorizer: Pre-fitted TF-IDF vectorizer
        svd_model: Pre-fitted SVD model
        feature_sets: List of feature sets to build ("A", "AB", "AB+T", "D", "PACK")
        sentiment_dir: Path to sentiment data directory
        max_features: Maximum TF-IDF vocabulary size
        topic_enabled: Whether to enable LDA topic features
        topic_n_topics: Number of LDA topics
        topic_max_features: Maximum vocabulary size for LDA

    Returns:
        FeatureSetResult with all requested feature matrices
    """
    builder = FeatureSetBuilder(
        sentiment_dir=sentiment_dir,
        max_features=max_features,
        topic_enabled=topic_enabled,
        topic_n_topics=topic_n_topics,
        topic_max_features=topic_max_features,
    )
    return builder.build(
        df,
        fit=fit,
        vectorizer=vectorizer,
        svd_model=svd_model,
        feature_sets=feature_sets,
    )


__all__ = [
    "FeatureSetResult",
    "FeatureSetBuilder",
    "build_feature_sets_v2",
    "BASE_FEATURE_COLUMNS",
    "EXTRA_FEATURE_COLUMNS",
    "SENTIMENT_FEATURE_COLUMNS",
]
