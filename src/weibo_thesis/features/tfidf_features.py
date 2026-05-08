"""TF-IDF text features with SVD and caching.

This module provides TF-IDF word vector features with:
- Configurable TF-IDF parameters
- SVD dimensionality reduction (optional)
- Cache management to avoid recomputation
- Data leakage prevention (fit only on train, transform on test)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import jieba
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import FeatureGroup, FeatureResult, register_feature_group

# Default TF-IDF parameters
DEFAULT_MAX_FEATURES = 1000
DEFAULT_MIN_DF = 50
DEFAULT_MAX_DF = 0.9
DEFAULT_NGRAM_RANGE = (1, 2)
DEFAULT_SVD_COMPONENTS = 20


def _space_tokenizer(text: str) -> list[str]:
    """Simple space tokenizer."""
    return text.split()


@dataclass
class WordTextVectorizer:
    """TF-IDF vectorizer specifically for word-level features.
    
    This class provides a convenient interface for fitting and transforming
    text data using TF-IDF with configurable parameters.
    """
    
    max_features: int = DEFAULT_MAX_FEATURES
    min_df: int = DEFAULT_MIN_DF
    max_df: float = DEFAULT_MAX_DF
    ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE
    sublinear_tf: bool = True
    word_vectorizer: TfidfVectorizer | None = None
    
    @property
    def fitted_vocabulary_size(self) -> int:
        """Get the size of the fitted vocabulary."""
        if self.word_vectorizer is None:
            return 0
        return len(self.word_vectorizer.get_feature_names_out())
    
    def _effective_min_df(self, document_count: int) -> int:
        """Get effective min_df based on document count."""
        return self.min_df if document_count >= self.min_df else 1
    
    def _effective_max_df(self, document_count: int) -> float:
        """Get effective max_df based on document count."""
        return self.max_df if document_count > 1 else 1.0
    
    def _build_vectorizer(self, document_count: int) -> TfidfVectorizer:
        """Build TF-IDF vectorizer with effective parameters."""
        return TfidfVectorizer(
            tokenizer=_space_tokenizer,
            token_pattern=None,
            lowercase=False,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self._effective_min_df(document_count),
            max_df=self._effective_max_df(document_count),
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=self.sublinear_tf,
        )
    
    def fit(self, word_text: pd.Series) -> "WordTextVectorizer":
        """Fit vectorizer on text data."""
        self.word_vectorizer = self._build_vectorizer(len(word_text))
        self.word_vectorizer.fit(word_text)
        return self
    
    def transform(self, word_text: pd.Series) -> sparse.csr_matrix:
        """Transform text data using fitted vectorizer."""
        if self.word_vectorizer is None:
            raise ValueError("word_vectorizer must be fitted before transform")
        return self.word_vectorizer.transform(word_text)
    
    def fit_transform(self, word_text: pd.Series) -> sparse.csr_matrix:
        """Fit and transform in one step."""
        self.fit(word_text)
        return self.transform(word_text)
    
    def get_feature_names_out(self) -> np.ndarray:
        """Get feature names."""
        if self.word_vectorizer is None:
            return np.asarray([], dtype=object)
        word_names = [
            f"tfidf__word__{name}" for name in self.word_vectorizer.get_feature_names_out().tolist()
        ]
        return np.asarray(word_names, dtype=object)

# Query keyword stopwords (to avoid the Chinese query keyword dominating features)
TFIDF_QUERY_KEYWORD_STOPWORDS = {"人工智能"}

# TF-IDF token filters reduce stock codes, pure numbers and fragmented
# characters that otherwise pollute TF-IDF vocabularies and SHAP explanations.
TOKEN_STRIP_PATTERN = re.compile(r"^[\W_]+|[\W_]+$")
SINGLE_ASCII_LETTER_PATTERN = re.compile(r"^[A-Za-z]$")
STOCK_CODE_PATTERN = re.compile(r"^(?:sh|sz)\d+$", re.IGNORECASE)
PURE_NUMBER_PATTERN = re.compile(r"^\d+(?:\.\d+)?$")
PERCENT_NUMBER_PATTERN = re.compile(r"^\d+(?:\.\d+)?[%％]$")
PURE_SYMBOL_PATTERN = re.compile(r"^[^\w\u4e00-\u9fff]+$", re.UNICODE)
SEMANTIC_ENGLISH_TOKEN_WHITELIST = {
    "AI", "AIGC", "AGI", "GPT", "GPT-4", "GPT-5", "LLM",
    "ChatGPT", "DeepSeek", "Claude", "Gemini", "Sora",
    "Agent", "Prompt", "RAG", "NLP",
}
SEMANTIC_ENGLISH_TOKEN_WHITELIST_LOWER = {
    token.lower() for token in SEMANTIC_ENGLISH_TOKEN_WHITELIST
}

# Low value tokens to filter
LOW_VALUE_TOKEN_SET = {
    "微博", "博文", "视频", "超话", "热搜", "话题", "网页链接", "链接",
    "全文", "展开", "发布", "转发", "评论", "点赞", "置顶", "分享",
    "直播", "推荐", "关注", "粉丝", "正文", "内容", "客户端", "来自",
    "今天", "今日", "刚刚", "刚才", "一下", "一个", "一些", "这个",
    "那个", "我们", "你们", "他们",
    "的", "了", "是", "在", "有", "和", "与", "或", "不", "也",
    "都", "就", "要", "会", "能", "可", "被", "把", "将", "对",
    "这", "那", "上", "下", "中", "里", "后", "前", "为", "到",
    "从", "当", "而", "却", "但", "而且", "因此", "所以", "因为",
    "如果", "虽然", "然而", "并且", "或者", "以及", "至于", "关于",
    "等", "大", "我", "说", "你", "年", "月", "人", "更",
    "每", "些", "各", "己", "己", "它", "她", "何", "哪", "谁",
    "得", "地", "着", "过", "来", "去", "只", "还", "又", "很",
    "最", "太", "再", "多", "少", "小", "好", "看", "想", "做",
    "用", "比", "让", "没", "没", "无", "算", "给", "但", "却",
    "。", "，", "、", "；", "：", "？", "！", "……", "——", "～",
    ".", ",", ";", ":", "?", "!", '"', '"', ''', ''', "（", "）",
    "【", "】", "[", "]", "{", "}", "(", ")", "<", ">", "/", "\\",
    "@", "#", "$", "%", "^", "&", "*", "+", "=", "_", "|", "~",
    "O", "O网页链接", "网页链接",
}


def normalize_tfidf_token(token: str) -> str:
    """Normalize outer punctuation while keeping meaningful inner forms."""
    return TOKEN_STRIP_PATTERN.sub("", token.strip())


def is_low_value_tfidf_token(token: str) -> bool:
    """Return True when a token is unsuitable for TF-IDF vocabulary use."""
    normalized = normalize_tfidf_token(token)
    if not normalized:
        return True
    if normalized in SEMANTIC_ENGLISH_TOKEN_WHITELIST:
        return False
    if normalized.lower() in SEMANTIC_ENGLISH_TOKEN_WHITELIST_LOWER:
        return False
    if normalized in TFIDF_QUERY_KEYWORD_STOPWORDS:
        return True
    if normalized.lower() in {word.lower() for word in TFIDF_QUERY_KEYWORD_STOPWORDS}:
        return True
    if normalized in LOW_VALUE_TOKEN_SET or normalized.lower() in LOW_VALUE_TOKEN_SET:
        return True
    if SINGLE_ASCII_LETTER_PATTERN.fullmatch(normalized):
        return True
    if STOCK_CODE_PATTERN.fullmatch(normalized):
        return True
    if PERCENT_NUMBER_PATTERN.fullmatch(normalized):
        return True
    if PURE_NUMBER_PATTERN.fullmatch(normalized):
        return True
    if PURE_SYMBOL_PATTERN.fullmatch(normalized):
        return True
    return False


@dataclass
class TfidfCache:
    """Cache manager for TF-IDF features.

    Handles caching with keys that include:
    - Data version (fingerprint of input data)
    - TF-IDF parameters
    - Split information (train/test)
    - Random seed
    """

    cache_dir: Path | None = None
    cache_version: int = 4

    def get_cache_key(
        self,
        data_fingerprint: str,
        split_name: str,  # "train" or "test"
        tfidf_params: dict[str, Any],
        random_state: int = 42,
    ) -> str:
        """Generate a cache key for TF-IDF features."""
        param_str = json.dumps(tfidf_params, sort_keys=True)
        key_parts = [
            f"v{self.cache_version}",
            split_name,
            f"data_{data_fingerprint[:16]}",
            f"params_{hashlib.md5(param_str.encode()).hexdigest()[:8]}",
            f"seed_{random_state}",
        ]
        return "_".join(key_parts)

    def get_cache_path(self, cache_key: str) -> Path | None:
        """Get the cache file path for a given key."""
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"tfidf_{cache_key}"

    def load(
        self,
        cache_key: str,
        metadata: dict[str, Any],
    ) -> tuple[Any, Any, list[str]] | None:
        """Load cached TF-IDF features.

        Returns:
            Tuple of (vectorizer, svd_model, feature_names) or None if cache miss
        """
        cache_path = self.get_cache_path(cache_key)
        if cache_path is None:
            return None

        metadata_file = cache_path / "metadata.json"
        vectorizer_file = cache_path / "vectorizer.joblib"
        svd_file = cache_path / "svd.joblib"
        names_file = cache_path / "feature_names.json"

        if not all(f.exists() for f in [metadata_file, vectorizer_file, names_file]):
            return None

        try:
            cached_metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if cached_metadata != metadata:
                return None

            vectorizer = joblib.load(vectorizer_file)
            names = json.loads(names_file.read_text(encoding="utf-8"))

            svd = None
            if svd_file.exists():
                svd = joblib.load(svd_file)

            return vectorizer, svd, names
        except Exception:
            return None

    def save(
        self,
        cache_key: str,
        metadata: dict[str, Any],
        vectorizer: TfidfVectorizer,
        feature_names: list[str],
        svd: TruncatedSVD | None = None,
    ) -> None:
        """Save TF-IDF features to cache."""
        cache_path = self.get_cache_path(cache_key)
        if cache_path is None:
            return

        cache_path.mkdir(parents=True, exist_ok=True)

        metadata_file = cache_path / "metadata.json"
        vectorizer_file = cache_path / "vectorizer.joblib"
        svd_file = cache_path / "svd.joblib"
        names_file = cache_path / "feature_names.json"

        metadata_file.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        names_file.write_text(
            json.dumps(feature_names, ensure_ascii=False),
            encoding="utf-8",
        )

        original_tokenizer = vectorizer.tokenizer
        vectorizer.tokenizer = str.split
        try:
            joblib.dump(vectorizer, vectorizer_file)
        finally:
            vectorizer.tokenizer = original_tokenizer

        if svd is not None:
            joblib.dump(svd, svd_file)


@dataclass
class TfidfFeatureGroup(FeatureGroup):
    """TF-IDF text feature group with SVD.

    Features:
    - TF-IDF word vectors (configurable dimension)
    - SVD reduced representations (optional)
    - SVD x time interaction features (optional)

    Important: This group maintains fitted vectorizer state.
    Call fit() before transform() on new data to avoid data leakage.
    """

    name: str = "tfidf_features"

    # TF-IDF parameters
    max_features: int = DEFAULT_MAX_FEATURES
    min_df: int = DEFAULT_MIN_DF
    max_df: float = DEFAULT_MAX_DF
    ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE
    sublinear_tf: bool = True

    # SVD parameters
    use_svd: bool = True
    svd_components: int = DEFAULT_SVD_COMPONENTS

    # Caching
    cache: TfidfCache | None = None
    cache_key_suffix: str = ""

    # Fitted state
    _vectorizer: TfidfVectorizer | None = field(default=None, repr=False)
    _svd: TruncatedSVD | None = field(default=None, repr=False)
    _tokenized_cache: dict[str, Any] = field(default_factory=dict, repr=False)

    # Internal feature name prefix
    _prefix: str = "tfidf"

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
        return normalize_tfidf_token(token)

    def _is_low_value_token(self, token: str) -> bool:
        """Check if token is low-value and should be filtered."""
        return is_low_value_tfidf_token(token)

    def _is_non_cjk_token(self, token: str) -> bool:
        """Check if token contains no Chinese characters and is mostly symbols."""
        has_chinese = any('\u4e00' <= c <= '\u9fff' for c in token)
        has_english = any(c.isalpha() and c.isascii() for c in token)
        has_number = any(c.isdigit() for c in token)
        if has_chinese or has_english or has_number:
            return False
        return True

    def _filter_tokens(self, tokens: list[str]) -> list[str]:
        """Filter tokens."""
        return [
            self._normalize_token(t)
            for t in tokens
            if t and not self._is_low_value_token(t)
        ]

    def _tokenize_for_tfidf(self, text: str) -> str:
        """Tokenize text for TF-IDF input."""
        tokens = jieba.lcut(text)
        filtered = self._filter_tokens(tokens)
        # Remove query keywords
        lowered_stopwords = {word.lower() for word in TFIDF_QUERY_KEYWORD_STOPWORDS}
        result = [
            t for t in filtered
            if t not in TFIDF_QUERY_KEYWORD_STOPWORDS and t.lower() not in lowered_stopwords
        ]
        # Join with single space and clean up multiple spaces
        joined = " ".join(result)
        # Remove multiple spaces
        while "  " in joined:
            joined = joined.replace("  ", " ")
        return joined.strip()

    def _tokenize_full(self, text: str) -> str:
        """Tokenize text for full features (keeps AI terms)."""
        tokens = jieba.lcut(text)
        filtered = self._filter_tokens(tokens)
        return " ".join(filtered)

    def _get_data_fingerprint(self, df: pd.DataFrame) -> str:
        """Get a fingerprint of the input data for cache key."""
        text = df.get("content_all", pd.Series("", index=df.index)).fillna("").astype(str)
        hashed = pd.util.hash_pandas_object(text, index=True, categorize=False).to_numpy()
        return hashlib.sha256(hashed.tobytes()).hexdigest()

    def _get_tfidf_params(self) -> dict[str, Any]:
        """Get TF-IDF parameters for cache key."""
        return {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "ngram_range": list(self.ngram_range),
            "sublinear_tf": self.sublinear_tf,
        }

    def fit(self, df: pd.DataFrame) -> "TfidfFeatureGroup":
        """Fit TF-IDF vectorizer on training data.

        IMPORTANT: This should only be called on training data to avoid data leakage.

        Args:
            df: Training DataFrame with 'content_all' column

        Returns:
            self for chaining
        """
        text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(self._safe_text)

        # Tokenize
        tokenized_text = text.map(self._tokenize_for_tfidf)

        # Build vectorizer
        self._vectorizer = TfidfVectorizer(
            tokenizer=lambda x: x.split(),
            token_pattern=None,
            lowercase=False,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=self.sublinear_tf,
        )
        self._vectorizer.fit(tokenized_text)

        # Fit SVD if enabled
        if self.use_svd:
            X = self._vectorizer.transform(tokenized_text)
            n_components = min(self.svd_components, X.shape[1] - 1, X.shape[0] - 1)
            if n_components >= 1:
                self._svd = TruncatedSVD(n_components=n_components, random_state=42)
                self._svd.fit(X)
            else:
                self._svd = None

        return self

    def transform(self, df: pd.DataFrame) -> FeatureResult:
        """Transform data using fitted TF-IDF vectorizer.

        Args:
            df: DataFrame with 'content_all' column

        Returns:
            FeatureResult with TF-IDF features
        """
        if self._vectorizer is None:
            raise ValueError("TfidfFeatureGroup must be fit before transform")

        text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(self._safe_text)
        tokenized_text = text.map(self._tokenize_for_tfidf)

        # Transform with TF-IDF
        X_tfidf = self._vectorizer.transform(tokenized_text)

        # Get feature names
        feature_names = [f"{self._prefix}__word__{name}" for name in self._vectorizer.get_feature_names_out()]

        # Add SVD features if enabled
        metadata = {"tfidf_vocabulary_size": len(feature_names)}

        if self.use_svd and self._svd is not None:
            X_svd = self._svd.transform(X_tfidf)
            svd_names = [f"tfidf__svd__{i:02d}" for i in range(X_svd.shape[1])]
            feature_names.extend(svd_names)

            # Concatenate
            X_combined = sparse.hstack([X_tfidf, sparse.csr_matrix(X_svd)], format="csr")
            metadata["svd_components"] = X_svd.shape[1]
        else:
            X_combined = X_tfidf

        return FeatureResult(
            matrix=X_combined,
            feature_names=feature_names,
            metadata=metadata,
        )

    def fit_transform(self, df: pd.DataFrame) -> FeatureResult:
        """Fit and transform in one step.

        Args:
            df: Training DataFrame

        Returns:
            FeatureResult with TF-IDF features
        """
        self.fit(df)
        return self.transform(df)

    def build(self, df: pd.DataFrame, fit: bool = True, **kwargs) -> FeatureResult:
        """Build TF-IDF features.

        Args:
            df: Input DataFrame
            fit: If True, fit vectorizer; if False, use existing vectorizer

        Returns:
            FeatureResult with TF-IDF features
        """
        if fit:
            return self.fit_transform(df)
        else:
            return self.transform(df)

    def get_feature_names(self) -> list[str]:
        """Return list of feature names."""
        if self._vectorizer is None:
            return []
        names = [f"{self._prefix}__word__{n}" for n in self._vectorizer.get_feature_names_out()]
        if self.use_svd and self._svd is not None:
            names.extend([f"tfidf__svd__{i:02d}" for i in range(self._svd.n_components)])
        return names


def build_tfidf_features(
    df: pd.DataFrame,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: int = DEFAULT_MIN_DF,
    max_df: float = DEFAULT_MAX_DF,
    ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE,
    sublinear_tf: bool = True,
    use_svd: bool = True,
    svd_components: int = DEFAULT_SVD_COMPONENTS,
    fit: bool = True,
    vectorizer: TfidfVectorizer | None = None,
    svd: TruncatedSVD | None = None,
    cache_dir: Path | str | None = None,
    cache_key: str | None = None,
) -> tuple[sparse.csr_matrix, list[str], dict[str, Any], TfidfVectorizer | None, TruncatedSVD | None]:
    """Convenience function to build TF-IDF features.

    Args:
        df: Input DataFrame
        max_features: Maximum TF-IDF vocabulary size
        min_df: Minimum document frequency
        max_df: Maximum document frequency
        ngram_range: N-gram range
        sublinear_tf: Use sublinear TF scaling
        use_svd: Whether to compute SVD features
        svd_components: Number of SVD components
        fit: Whether to fit the vectorizer
        vectorizer: Pre-fitted vectorizer (for transform-only)
        svd: Pre-fitted SVD model
        cache_dir: Directory to cache TF-IDF vectorizer and SVD model
        cache_key: Optional cache key for this specific computation

    Returns:
        Tuple of (feature_matrix, feature_names, metadata, vectorizer, svd_model)
    """
    cache = TfidfCache(cache_dir=Path(cache_dir) if cache_dir else None)

    text = df.get("content_all", pd.Series("", index=df.index)).fillna("").astype(str)

    def tokenize(t):
        tokens = jieba.lcut(t)
        filtered = []
        for x in tokens:
            if is_low_value_tfidf_token(x):
                continue
            filtered.append(normalize_tfidf_token(x))
        joined = " ".join(filtered)
        while "  " in joined:
            joined = joined.replace("  ", " ")
        return joined.strip()

    tokenized_text = text.map(tokenize)

    tfidf_params = {
        "max_features": max_features,
        "min_df": min_df,
        "max_df": max_df,
        "ngram_range": list(ngram_range),
        "sublinear_tf": sublinear_tf,
    }

    if fit:
        cached = cache.load(cache_key or "default", {
            "params": tfidf_params,
            "use_svd": use_svd,
            "svd_components": svd_components,
        })

        if cached is not None:
            vectorizer, svd, feature_names = cached
        else:
            vectorizer = TfidfVectorizer(
                tokenizer=lambda x: x.split(),
                token_pattern=None,
                lowercase=False,
                ngram_range=ngram_range,
                max_features=max_features,
                min_df=min_df,
                max_df=max_df,
                use_idf=True,
                smooth_idf=True,
                sublinear_tf=sublinear_tf,
            )
            vectorizer.fit(tokenized_text)

            if use_svd:
                X_tfidf_temp = vectorizer.transform(tokenized_text)
                n_components = min(svd_components, X_tfidf_temp.shape[1] - 1, X_tfidf_temp.shape[0] - 1)
                if n_components >= 1:
                    svd = TruncatedSVD(n_components=n_components, random_state=42)
                    svd.fit(X_tfidf_temp)
                else:
                    svd = None
            else:
                svd = None

            feature_names = [f"tfidf__word__{n}" for n in vectorizer.get_feature_names_out()]

            cache.save(cache_key or "default", {
                "params": tfidf_params,
                "use_svd": use_svd,
                "svd_components": svd_components,
            }, vectorizer, feature_names, svd)

    if vectorizer is None:
        raise ValueError("vectorizer must be provided when fit=False")

    # Get feature names from vectorizer
    feature_names = [f"tfidf__word__{n}" for n in vectorizer.get_feature_names_out()]

    X_tfidf = vectorizer.transform(tokenized_text)

    if use_svd and svd is not None:
        X_svd = svd.transform(X_tfidf)
    else:
        X_svd = None

    metadata = {"tfidf_vocabulary_size": len(feature_names)}

    if use_svd and X_svd is not None:
        X_combined = sparse.hstack([X_tfidf, sparse.csr_matrix(X_svd)], format="csr")
        full_feature_names = feature_names + [f"tfidf__svd__{i:02d}" for i in range(X_svd.shape[1])]
        metadata["svd_components"] = X_svd.shape[1]
    else:
        X_combined = X_tfidf
        full_feature_names = feature_names

    return X_combined, full_feature_names, metadata, vectorizer, svd


# Register the feature group
register_feature_group(TfidfFeatureGroup)


# ============================================================================
# Vocabulary Review Utilities
# ============================================================================

AI_TOKEN_WHITELIST = {
    "ai", "aigc", "agent", "chatgpt", "deepseek", "gpt", "llm",
    "人工智能", "大模型", "多模态", "机器人", "智能", "智能体",
    "机器学习", "模型", "算法", "算力", "生成式", "自动驾驶",
}

ITERATIVE_REVIEW_LOW_VALUE_SET = {
    "平台词", "应用", "场景", "能力", "功能", "产品", "服务",
    "工具", "系统", "技术", "可以", "通过", "提供", "平台",
}


def export_vocabulary_review(vectorizer: Any, output_path: str | Path) -> Path:
    """Export vocabulary for review.
    
    Args:
        vectorizer: Fitted TF-IDF vectorizer
        output_path: Path to save vocabulary CSV
        
    Returns:
        Path to the saved file
    """
    terms = []
    if hasattr(vectorizer, "get_feature_names_out"):
        terms = [name for name in vectorizer.get_feature_names_out()]
    
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"term": terms}).to_csv(output, index=False, encoding="utf-8-sig")
    return output


def _review_vocabulary_terms(terms: list[str]) -> list[str]:
    """Review vocabulary terms and identify low-value ones.
    
    Args:
        terms: List of terms to review
        
    Returns:
        List of terms to remove
    """
    removed: list[str] = []
    for term in terms:
        normalized = term.strip()
        parts = [part for part in normalized.split() if part]
        
        if not normalized:
            removed.append(term)
            continue
            
        # Keep AI tokens
        if any(token in AI_TOKEN_WHITELIST for token in parts):
            continue
            
        # Remove low-value terms
        if normalized in ITERATIVE_REVIEW_LOW_VALUE_SET:
            removed.append(term)
            continue
            
        if any(part in ITERATIVE_REVIEW_LOW_VALUE_SET for part in parts):
            removed.append(term)
            continue
            
        # Remove repeated tokens
        if len(parts) == 2 and parts[0] == parts[1]:
            removed.append(term)
            continue
            
    return sorted(set(removed))


def run_iterative_vocabulary_review(
    text_series: pd.Series,
    *, 
    output_dir: str | Path,
    max_features: int = DEFAULT_MAX_FEATURES,
    max_rounds: int = 10,
    reviewer: Callable[[list[str]], list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Run iterative vocabulary review to improve feature quality.
    
    Args:
        text_series: Series of text data
        output_dir: Directory to save review results
        max_features: Maximum vocabulary size
        max_rounds: Maximum number of review rounds
        reviewer: Custom reviewer function (optional)
        
    Returns:
        List of review history
    """
    reviewer = reviewer or _review_vocabulary_terms
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Keep the vocabulary review consistent with the main TF-IDF construction
    cumulative_stopwords: set[str] = set(TFIDF_QUERY_KEYWORD_STOPWORDS)
    history: list[dict[str, Any]] = []
    
    def tokenize(text: str) -> list[str]:
        tokens = jieba.lcut(text)
        filtered = []
        for token in tokens:
            normalized = normalize_tfidf_token(token)
            if (
                is_low_value_tfidf_token(token)
                or normalized in cumulative_stopwords
                or normalized.lower() in cumulative_stopwords
            ):
                continue
            filtered.append(normalized)
        return filtered
    
    for round_index in range(1, max_rounds + 1):
        # Tokenize with current stopwords
        tokenized_text = text_series.fillna("").astype(str).map(
            lambda text: " ".join(tokenize(text))
        )
        
        # Build vectorizer
        vectorizer = TfidfVectorizer(
            tokenizer=lambda x: x.split(),
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=1,
            max_df=1.0,
            sublinear_tf=True,
        )
        vectorizer.fit(tokenized_text)
        
        # Get terms
        terms = vectorizer.get_feature_names_out().tolist()
        
        # Review terms
        removed_terms = reviewer(terms)
        cumulative_stopwords.update(removed_terms)
        
        # Save results
        csv_path = output_path / f"iteration_{round_index:02d}_vocabulary.csv"
        pd.DataFrame({
            "term": terms,
            "removed_in_this_round": [term in removed_terms for term in terms]
        }).to_csv(csv_path, index=False, encoding="utf-8-sig")
        
        # Update history
        history.append({
            "iteration": round_index,
            "vocabulary_path": str(csv_path),
            "terms": terms,
            "removed_terms": removed_terms,
            "cumulative_stopwords": sorted(cumulative_stopwords),
        })
        
        # Stop if no terms removed
        if not removed_terms:
            break
    
    # Save summary
    (output_path / "iteration_summary.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    
    return history


__all__ = [
    "TfidfFeatureGroup",
    "WordTextVectorizer",
    "TfidfCache",
    "build_tfidf_features",
    "export_vocabulary_review",
    "run_iterative_vocabulary_review",
    "DEFAULT_MAX_FEATURES",
    "DEFAULT_MIN_DF",
    "DEFAULT_MAX_DF",
    "DEFAULT_NGRAM_RANGE",
    "DEFAULT_SVD_COMPONENTS",
    "TFIDF_QUERY_KEYWORD_STOPWORDS",
    "LOW_VALUE_TOKEN_SET",
    "AI_TOKEN_WHITELIST",
    "ITERATIVE_REVIEW_LOW_VALUE_SET",
]
