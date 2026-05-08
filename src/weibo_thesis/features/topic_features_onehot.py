"""Topic特征One-Hot编码版本

这个版本解决了：
1. 对top_topic_idx做One-Hot编码，每个topic一个特征
2. 不保留所有15个topic的概率
3. 便于解释：哪些topic更容易成为高热度帖子
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jieba
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from .base import FeatureGroup, FeatureResult


@dataclass
class OneHotTopicFeatureGroup(FeatureGroup):
    """Topic One-Hot编码特征组

    Features:
    - One-Hot编码的topic归属（每个topic一个特征）
    - top_topic_idx: 主导topic索引
    - topic_entropy: Topic分布的熵

    优点：
    - 便于解释：哪些topic与高热度相关
    - 特征数量可控（n_topics + 2个特征）
    - 避免"是在"等介词
    """

    name: str = "onehot_topic_features"

    n_topics: int = 15
    max_features: int = 3000
    min_df: int = 30
    max_df: float = 0.85
    random_state: int = 42
    max_iter: int = 20
    learning_method: str = "online"

    STOPWORDS: set[str] = field(default_factory=lambda: {
        "的", "是", "在", "了", "和", "有", "我", "你", "他", "她", "它",
        "这", "那", "都", "也", "就", "要", "会", "能", "可以", "一个",
        "一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
        "没有", "不是", "没", "不", "很", "太", "最", "更", "还", "又",
        "但", "而", "却", "只", "被", "把", "让", "给", "跟", "从",
        "为", "为了", "因为", "所以", "如果", "虽然", "即使",
        "就", "才", "已", "已经", "曾", "曾经",
        "微博", "转发", "评论", "回复", "来自", "展开", "全文",
        "今天", "昨天", "明天", "现在", "刚才", "刚刚", "一下", "一些",
        "这个", "那个", "我们", "你们", "他们", "自己",
    })

    _lda_model: LatentDirichletAllocation | None = field(default=None, repr=False)
    _vectorizer: CountVectorizer | None = field(default=None, repr=False)
    _topic_words: list[list[str]] | None = field(default=None, repr=False)
    _is_fitted: bool = field(default=False, repr=False)

    def _safe_text(self, value: object) -> str:
        if value is None:
            return ""
        try:
            if pd.isna(value):
                return ""
        except TypeError:
            pass
        return str(value)

    def _tokenize_text(self, text: str) -> list[str]:
        tokens = jieba.lcut(text)
        filtered = []
        for token in tokens:
            if not token or len(token) <= 1:
                continue
            if token in self.STOPWORDS or token.lower() in self.STOPWORDS:
                continue
            if not token.isalnum():
                continue
            filtered.append(token)
        return filtered

    def _get_topic_label(self, topic_idx: int, topic_words: list[str]) -> str:
        top_words = topic_words[:2]
        label = "_".join(top_words)
        if len(label) > 20:
            label = label[:17] + "..."
        return f"topic{topic_idx}_{label}"

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build One-Hot encoded topic features.

        Args:
            df: DataFrame with 'content_all' column
            fit: If True, fit LDA model
            **kwargs: Additional parameters

        Returns:
            FeatureResult with One-Hot topic features
        """
        text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(self._safe_text)
        tokenized = text.map(lambda t: " ".join(self._tokenize_text(t)))

        count_vectorizer = kwargs.get("count_vectorizer")
        lda_model = kwargs.get("lda_model")
        topic_words = kwargs.get("topic_words")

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

            for topic_idx in range(effective_n_topics):
                topic = self._lda_model.components_[topic_idx]
                top_word_indices = topic.argsort()[:-11:-1]
                topic_terms = [feature_names[i] for i in top_word_indices]
                self._topic_words.append(topic_terms)

            self._is_fitted = True
        else:
            if count_vectorizer is None or lda_model is None:
                if self._vectorizer is None or self._lda_model is None:
                    raise ValueError("Model must be fitted first or provide pre-fitted models")
                count_vectorizer = self._vectorizer
                lda_model = self._lda_model
                topic_words = self._topic_words

            doc_term_matrix = count_vectorizer.transform(tokenized)
            topic_distribution = lda_model.transform(doc_term_matrix)

        current_topic_words = self._topic_words if fit else (topic_words or None)

        # 计算主导topic（One-Hot编码）
        top_topic_idx = np.argmax(topic_distribution, axis=1)
        n_effective_topics = topic_distribution.shape[1]

        # One-Hot编码
        onehot_topics = np.zeros((len(df), n_effective_topics), dtype=float)
        for i, idx in enumerate(top_topic_idx):
            onehot_topics[i, idx] = 1.0

        # Topic熵
        topic_entropy = -np.sum(
            topic_distribution * np.log(topic_distribution + 1e-10),
            axis=1
        )

        # 生成特征名
        topic_feature_names = []
        if current_topic_words:
            for topic_idx in range(n_effective_topics):
                label = self._get_topic_label(topic_idx, current_topic_words[topic_idx])
                topic_feature_names.append(f"topic__is_{label}")
        else:
            for topic_idx in range(n_effective_topics):
                topic_feature_names.append(f"topic__is_topic{topic_idx}")

        # 拼接特征：One-Hot topics + top_topic_idx + entropy
        final_matrix = np.column_stack([onehot_topics, top_topic_idx, topic_entropy])
        final_names = topic_feature_names + ["topic__top_topic_idx", "topic__entropy"]

        metadata = {
            "n_topics": n_effective_topics,
            "topic_words": current_topic_words,
            "onehot_encoding": True,
        }

        if fit:
            metadata["_count_vectorizer"] = self._vectorizer
            metadata["_lda_model"] = self._lda_model
            metadata["_topic_words"] = self._topic_words

        return FeatureResult(
            matrix=sparse.csr_matrix(final_matrix.astype(float)),
            feature_names=final_names,
            metadata=metadata,
        )


def build_onehot_topic_features(
    df: pd.DataFrame,
    n_topics: int = 15,
    max_features: int = 3000,
    min_df: int = 30,
    max_df: float = 0.85,
    fit: bool = True,
    count_vectorizer=None,
    lda_model=None,
    topic_words=None,
) -> FeatureResult:
    """Convenience function to build One-Hot topic features.

    Returns:
        FeatureResult with One-Hot encoded topic features
    """
    feature_group = OneHotTopicFeatureGroup(
        n_topics=n_topics,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
    )
    return feature_group.build(
        df,
        fit=fit,
        count_vectorizer=count_vectorizer,
        lda_model=lda_model,
        topic_words=topic_words,
    )


__all__ = ["OneHotTopicFeatureGroup", "build_onehot_topic_features"]
