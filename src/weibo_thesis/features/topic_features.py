"""LDA Topic features.

This module provides LDA (Latent Dirichlet Allocation) topic model features:
- Topic distribution vector per document
- Top topic assignment per document
- Topic coherence and related metadata
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import jieba
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from .base import FeatureGroup, FeatureResult, register_feature_group

AI_TOPIC_EXCLUDE_TERMS = {
    "人工智能", "ai", "大模型", "机器人", "算法", "智能",
    "chatgpt", "gpt", "deepseek", "llm", "aigc", "agent",
    "多模态", "智能体", "机器学习", "算力", "生成式", "自动驾驶",
}

LOW_VALUE_TOKEN_SET = {
    "微博", "博文", "视频", "超话", "热搜", "话题", "网页链接", "链接",
    "全文", "展开", "发布", "转发", "评论", "点赞", "置顶", "分享",
    "直播", "推荐", "关注", "粉丝", "正文", "内容", "客户端", "来自",
    "今天", "今日", "刚刚", "刚才", "一下", "一个", "一些", "这个",
    "那个", "我们", "你们", "他们",
    "的", "是", "在", "了", "和", "有", "我", "你", "他", "她", "它",
    "这", "那", "都", "也", "就", "要", "会", "能", "可以",
    "没有", "不是", "没", "不", "很", "太", "最", "更", "还", "又",
    "但", "而", "却", "只", "被", "把", "让", "给", "跟", "从",
    "为", "为了", "因为", "所以", "如果", "虽然", "即使",
    "已", "已经", "曾", "曾经",
}


@dataclass
class TopicFeatureGroup(FeatureGroup):
    """LDA Topic feature group.

    Features:
    - topic_distribution: Topic proportion vector for each document
    - top_topic: The dominant topic for each document
    - topic_entropy: Entropy of topic distribution (topic diversity)

    The LDA model is trained on the corpus to discover latent topics.
    AI-related topics are detected and excluded from feature names for interpretability.
    """

    name: str = "topic_features"

    n_topics: int = 15
    max_features: int = 3000
    min_df: int = 30
    max_df: float = 0.85
    random_state: int = 42
    max_iter: int = 20
    learning_method: str = "online"
    exclude_ai_topics: bool = True

    _lda_model: LatentDirichletAllocation | None = field(default=None, repr=False)
    _vectorizer: CountVectorizer | None = field(default=None, repr=False)
    _topic_words: list[list[str]] | None = field(default=None, repr=False)
    _is_fitted: bool = field(default=False, repr=False)

    def _safe_text(self, value: object) -> str:
        """Convert value to safe text string."""
        if value is None:
            return ""
        try:
            if pd.isna(value):
                return ""
        except TypeError:
            pass
        return str(value)

    def _tokenize_text(self, text: str) -> list[str]:
        """Tokenize text using jieba and filter low-value tokens."""
        tokens = jieba.lcut(text)
        filtered = []
        for token in tokens:
            if not token or token in LOW_VALUE_TOKEN_SET:
                continue
            if token.lower() in LOW_VALUE_TOKEN_SET:
                continue
            if len(token) == 1 and not token.isalnum():
                continue
            filtered.append(token)
        return filtered

    def _is_ai_topic(self, topic_words: list[str]) -> bool:
        """Detect if a topic is primarily AI-related."""
        ai_count = sum(1 for word in topic_words[:10] if word in AI_TOPIC_EXCLUDE_TERMS)
        return ai_count >= 3

    def _is_stopword_topic(self, topic_words: list[str]) -> bool:
        """Detect if a topic is primarily composed of stopwords."""
        stopword_count = sum(1 for word in topic_words[:10] if word in LOW_VALUE_TOKEN_SET)
        return stopword_count >= 5

    def _get_topic_label(self, topic_idx: int, topic_words: list[str]) -> str:
        """Generate a human-readable topic label from top words."""
        top_words = topic_words[:3]
        label = "_".join(top_words)
        if len(label) > 30:
            label = label[:27] + "..."
        return f"topic{topic_idx}_{label}"

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build LDA topic features.

        Args:
            df: DataFrame with 'content_all' column
            fit: If True, fit LDA model; if False, transform only
            **kwargs: Additional parameters including:
                - count_vectorizer: Pre-fitted CountVectorizer
                - lda_model: Pre-fitted LDA model
                - topic_words: List of topic words
                - ai_topic_indices: Set of AI-related topic indices

        Returns:
            FeatureResult with topic features
        """
        text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(self._safe_text)
        tokenized = text.map(lambda t: " ".join(self._tokenize_text(t)))

        count_vectorizer = kwargs.get("count_vectorizer")
        lda_model = kwargs.get("lda_model")
        topic_words = kwargs.get("topic_words")
        ai_topic_indices = kwargs.get("ai_topic_indices", set())

        if fit:
            self._vectorizer = CountVectorizer(
                max_features=self.max_features,
                min_df=self.min_df,
                max_df=self.max_df,
                token_pattern=r"(?u)\b\w+\b",
            )
            doc_term_matrix = self._vectorizer.fit_transform(tokenized)

            effective_n_topics = min(self.n_topics, doc_term_matrix.shape[1] - 1, 100)
            if effective_n_topics < 2:
                return FeatureResult(
                    matrix=sparse.csr_matrix((len(df), 0)),
                    feature_names=[],
                    metadata={"error": "Not enough vocabulary for LDA"},
                )

            self._lda_model = LatentDirichletAllocation(
                n_components=effective_n_topics,
                random_state=self.random_state,
                max_iter=self.max_iter,
                learning_method=self.learning_method,
                learning_offset=50.0,
                n_jobs=-1,
            )
            topic_distribution = self._lda_model.fit_transform(doc_term_matrix)

            feature_names = self._vectorizer.get_feature_names_out()
            self._topic_words = []
            self._ai_topic_indices = set()
            self._stopword_topic_indices = set()

            for topic_idx in range(effective_n_topics):
                topic = self._lda_model.components_[topic_idx]
                top_word_indices = topic.argsort()[:-11:-1]
                topic_terms = [feature_names[i] for i in top_word_indices]
                self._topic_words.append(topic_terms)

                if self.exclude_ai_topics and self._is_ai_topic(topic_terms):
                    self._ai_topic_indices.add(topic_idx)
                elif self._is_stopword_topic(topic_terms):
                    self._stopword_topic_indices.add(topic_idx)

            self._is_fitted = True
        else:
            if count_vectorizer is None or lda_model is None:
                if self._vectorizer is None or self._lda_model is None:
                    raise ValueError("Model must be fitted first (fit=True) or provide pre-fitted models")
                count_vectorizer = self._vectorizer
                lda_model = self._lda_model
                topic_words = self._topic_words
                ai_topic_indices = self._ai_topic_indices
            doc_term_matrix = count_vectorizer.transform(tokenized)
            topic_distribution = lda_model.transform(doc_term_matrix)

        current_topic_words = self._topic_words if fit else (topic_words or None)
        current_ai_indices = self._ai_topic_indices if fit else (ai_topic_indices or set())
        current_stopword_indices = getattr(self, '_stopword_topic_indices', set()) if fit else set()

        feature_matrix_list = []
        feature_names_list = []

        for topic_idx in range(topic_distribution.shape[1]):
            if self.exclude_ai_topics and topic_idx in current_ai_indices:
                continue
            if topic_idx in current_stopword_indices:
                continue
            feature_matrix_list.append(topic_distribution[:, topic_idx])
            if current_topic_words:
                label = self._get_topic_label(topic_idx, current_topic_words[topic_idx])
            else:
                label = f"topic{topic_idx}"
            feature_names_list.append(f"topic__{label}")

        if not feature_matrix_list:
            return FeatureResult(
                matrix=sparse.csr_matrix((len(df), 0)),
                feature_names=[],
                metadata={"warning": "All topics excluded as AI-related"},
            )

        topic_matrix = np.column_stack(feature_matrix_list)

        top_topic_idx = np.argmax(topic_distribution, axis=1)
        topic_entropy = -np.sum(
            topic_distribution * np.log(topic_distribution + 1e-10),
            axis=1
        )

        final_matrix = np.column_stack([topic_matrix, top_topic_idx, topic_entropy])
        final_names = feature_names_list + ["topic__top_topic_idx", "topic__entropy"]

        metadata = {
            "n_topics": topic_distribution.shape[1],
            "excluded_ai_topics": list(current_ai_indices) if self.exclude_ai_topics else [],
            "excluded_stopword_topics": list(current_stopword_indices),
            "topic_words": current_topic_words,
        }

        if fit:
            metadata["_count_vectorizer"] = self._vectorizer
            metadata["_lda_model"] = self._lda_model
            metadata["_topic_words"] = self._topic_words
            metadata["_ai_topic_indices"] = self._ai_topic_indices
            metadata["_stopword_topic_indices"] = self._stopword_topic_indices

        return FeatureResult(
            matrix=sparse.csr_matrix(final_matrix.astype(float)),
            feature_names=final_names,
            metadata=metadata,
        )

    def get_feature_names(self) -> list[str]:
        """Return list of feature names produced by this group."""
        if not self._is_fitted or not self._topic_words:
            return [f"topic__topic{i}" for i in range(self.n_topics)]

        names = []
        for topic_idx in range(len(self._topic_words)):
            if self.exclude_ai_topics and topic_idx in self._ai_topic_indices:
                continue
            label = self._get_topic_label(topic_idx, self._topic_words[topic_idx])
            names.append(f"topic__{label}")

        names.extend(["topic__top_topic_idx", "topic__entropy"])
        return names


def build_topic_features(
    df: pd.DataFrame,
    n_topics: int = 15,
    max_features: int = 3000,
    min_df: int = 30,
    max_df: float = 0.85,
    fit: bool = True,
    exclude_ai_topics: bool = True,
    count_vectorizer=None,
    lda_model=None,
    topic_words=None,
    ai_topic_indices=None,
) -> FeatureResult:
    """Convenience function to build topic features.

    Args:
        df: Input DataFrame
        n_topics: Number of topics for LDA
        max_features: Maximum vocabulary size for CountVectorizer
        min_df: Minimum document frequency
        max_df: Maximum document frequency
        fit: Whether to fit the LDA model
        exclude_ai_topics: Whether to exclude AI-related topics
        count_vectorizer: Pre-fitted CountVectorizer (for transform only)
        lda_model: Pre-fitted LDA model (for transform only)
        topic_words: List of topic words (for transform only)
        ai_topic_indices: Set of AI-related topic indices (for transform only)

    Returns:
        FeatureResult with topic features
    """
    group = TopicFeatureGroup(
        n_topics=n_topics,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        exclude_ai_topics=exclude_ai_topics,
    )
    return group.build(
        df,
        fit=fit,
        count_vectorizer=count_vectorizer,
        lda_model=lda_model,
        topic_words=topic_words,
        ai_topic_indices=ai_topic_indices,
    )


register_feature_group(TopicFeatureGroup)
