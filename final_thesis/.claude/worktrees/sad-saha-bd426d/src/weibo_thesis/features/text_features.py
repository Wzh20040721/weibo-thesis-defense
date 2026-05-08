"""Text-derived features.

This module provides text-based features extracted from post content:
- Text length metrics
- Punctuation counts and densities
- Sentence structure features
- Special content indicators (links, mentions, topics)
- Token-based features
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import jieba
import numpy as np
import pandas as pd

from .base import FeatureGroup, FeatureResult, register_feature_group

# Constants
SENTENCE_DELIMITERS = r"[。！？!?；;\n]"
PUNCTUATION_PATTERN = r"[，。！？：,.!?;、…—·（）()\[\]【】《》'\"]"
TOKEN_STRIP_PATTERN = re.compile(r"^[\W_]+|[\W_]+$")
PURE_DIGIT_PATTERN = re.compile(r"^\d+(?:\.\d+)?$")

AI_TERMS = ["人工智能", "AI", "大模型", "机器人", "算法", "智能"]
POSITIVE_HINTS = ["厉害", "突破", "喜欢", "惊艳", "好用"]
NEGATIVE_HINTS = ["焦虑", "担忧", "风险", "失业", "害怕"]

# Low-value tokens to filter
LOW_VALUE_TOKEN_SET = {
    "微博", "博文", "视频", "超话", "热搜", "话题", "网页链接", "链接",
    "全文", "展开", "发布", "转发", "评论", "点赞", "置顶", "分享",
    "直播", "推荐", "关注", "粉丝", "正文", "内容", "客户端", "来自",
    "今天", "今日", "刚刚", "刚才", "一下", "一个", "一些", "这个",
    "那个", "我们", "你们", "他们",
}


@dataclass
class TextFeatureGroup(FeatureGroup):
    """Text-derived feature group.

    Individual features:
    - text_length: Character count
    - question_count: Question mark count
    - exclaim_count: Exclamation mark count
    - sentence_count: Sentence count
    - avg_sentence_length: Average sentence length
    - punctuation_count: Total punctuation count
    - punctuation_density: Punctuation ratio
    - has_link: Whether content contains links
    - mention_count: @ mention count
    - topic_count: # topic # count
    - digit_count: Numeric character count
    - token_count: Token count after filtering
    - type_token_ratio: Unique token ratio
    - ai_term_count: AI-related term count
    - positive_hint_count: Positive sentiment hint count
    - negative_hint_count: Negative sentiment hint count
    """

    name: str = "text_features"

    # Configuration for individual features
    enabled_features: dict[str, bool] = field(default_factory=lambda: {
        "text_length": True,
        "question_count": True,
        "exclaim_count": True,
        "sentence_count": True,
        "avg_sentence_length": True,
        "punctuation_count": True,
        "punctuation_density": True,
        "has_link": True,
        "mention_count": True,
        "topic_count": True,
        "digit_count": True,
        "token_count": True,
        "type_token_ratio": True,
        "ai_term_count": True,
        "positive_hint_count": True,
        "negative_hint_count": True,
    })

    # Token whitelist for AI terms
    ai_token_whitelist: set[str] = field(default_factory=lambda: {
        "ai", "aigc", "agent", "chatgpt", "deepseek", "gpt", "llm",
        "人工智能", "大模型", "多模态", "机器人", "智能", "智能体",
        "机器学习", "模型", "算法", "算力", "生成式", "自动驾驶",
    })

    _tokenized_cache: dict[str, Any] = field(default_factory=dict, repr=False)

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

    def _normalize_token(self, token: str) -> str:
        """Normalize a token by stripping non-word characters."""
        return TOKEN_STRIP_PATTERN.sub("", token.strip())

    def _is_ai_token(self, token: str) -> bool:
        """Check if token is an AI-related term."""
        normalized = self._normalize_token(token)
        return normalized in self.ai_token_whitelist or normalized.lower() in self.ai_token_whitelist

    def _is_low_value_token(self, token: str) -> bool:
        """Check if token is low-value and should be filtered."""
        normalized = self._normalize_token(token)
        if not normalized:
            return True
        if self._is_ai_token(normalized):
            return False
        if PUNCTUATION_PATTERN.fullmatch(normalized) if PUNCTUATION_PATTERN else False:
            return True
        if PURE_DIGIT_PATTERN.fullmatch(normalized):
            return True
        if normalized in LOW_VALUE_TOKEN_SET or normalized.lower() in LOW_VALUE_TOKEN_SET:
            return True
        if len(normalized) == 1:
            return True
        return False

    def _filter_tokens(self, tokens: list[str]) -> list[str]:
        """Filter tokens to remove low-value items."""
        return [self._normalize_token(token) for token in tokens if not self._is_low_value_token(token)]

    def _tokenize_text(self, text: str) -> list[str]:
        """Tokenize text using jieba."""
        return self._filter_tokens(jieba.lcut(text))

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build all enabled text features.

        Args:
            df: DataFrame with 'content_all' column
            fit: Ignored for this group (no fitting required)

        Returns:
            FeatureResult with text features
        """
        text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(self._safe_text)
        tokenized = text.map(lambda t: " ".join(self._tokenize_text(t)))

        features = pd.DataFrame(index=df.index)
        enabled = self.enabled_features

        if enabled.get("text_length", True):
            features["text_length"] = text.str.len().astype(float)

        if enabled.get("question_count", True):
            features["question_count"] = text.str.count(r"\?") + text.str.count("？")

        if enabled.get("exclaim_count", True):
            features["exclaim_count"] = text.str.count(r"!") + text.str.count("！")

        if enabled.get("sentence_count", True):
            sentence_counts = text.str.count(SENTENCE_DELIMITERS)
            features["sentence_count"] = sentence_counts.add(1).clip(lower=1).astype(float)

        if enabled.get("avg_sentence_length", True):
            text_len = features.get("text_length", text.str.len())
            sent_count = features.get("sentence_count", text.str.count(SENTENCE_DELIMITERS).add(1).clip(lower=1))
            features["avg_sentence_length"] = text_len / sent_count.replace(0, 1.0)

        if enabled.get("punctuation_count", True):
            features["punctuation_count"] = text.str.count(PUNCTUATION_PATTERN).astype(float)

        if enabled.get("punctuation_density", True):
            text_len = features.get("text_length", text.str.len())
            punct_count = features.get("punctuation_count", text.str.count(PUNCTUATION_PATTERN))
            features["punctuation_density"] = punct_count / text_len.replace(0, 1.0)

        if enabled.get("has_link", True):
            features["has_link"] = text.str.contains(r"https?://|网页链接", regex=True).fillna(False).astype(int)

        if enabled.get("mention_count", True):
            features["mention_count"] = text.str.count(r"@")

        if enabled.get("topic_count", True):
            features["topic_count"] = text.str.count(r"#").floordiv(2)

        if enabled.get("digit_count", True):
            features["digit_count"] = text.str.count(r"\d")

        if enabled.get("token_count", True):
            token_lists = tokenized.str.split()
            features["token_count"] = token_lists.map(len)

        if enabled.get("type_token_ratio", True):
            token_lists = tokenized.str.split()
            features["type_token_ratio"] = token_lists.map(
                lambda tokens: len(set(tokens)) / len(tokens) if tokens else 0.0
            )

        if enabled.get("ai_term_count", True):
            features["ai_term_count"] = text.map(lambda v: sum(1 for term in AI_TERMS if term in v))

        if enabled.get("positive_hint_count", True):
            features["positive_hint_count"] = text.map(
                lambda v: sum(1 for term in POSITIVE_HINTS if term in v)
            )

        if enabled.get("negative_hint_count", True):
            features["negative_hint_count"] = text.map(
                lambda v: sum(1 for term in NEGATIVE_HINTS if term in v)
            )

        # Add prefix to feature names
        feature_names = [f"text__{col}" for col in features.columns]
        matrix = sparse.csr_matrix(features.to_numpy(dtype=float))

        return FeatureResult(
            matrix=matrix,
            feature_names=feature_names,
            metadata={"text_features": features.to_dict()},
        )

    def get_feature_names(self) -> list[str]:
        """Return list of feature names produced by this group."""
        return [f"text__{name}" for name, enabled in self.enabled_features.items() if enabled]


def build_text_features(
    df: pd.DataFrame,
    enabled_features: dict[str, bool] | None = None,
    fit: bool = True,
) -> FeatureResult:
    """Convenience function to build text features.

    Args:
        df: Input DataFrame
        enabled_features: Dict of feature_name -> enabled
        fit: Ignored for this group

    Returns:
        FeatureResult with text features
    """
    group = TextFeatureGroup(
        enabled_features=enabled_features if enabled_features else {}
    )
    return group.build(df, fit=fit)


# Register the feature group
register_feature_group(TextFeatureGroup)
