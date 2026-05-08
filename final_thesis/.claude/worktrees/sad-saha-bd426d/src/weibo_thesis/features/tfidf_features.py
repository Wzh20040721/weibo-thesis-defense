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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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

# Query keyword stopwords (to avoid query keyword dominating features)
TFIDF_QUERY_KEYWORD_STOPWORDS = {"人工智能", "AI", "ai"}

# Low value tokens to filter
LOW_VALUE_TOKEN_SET = {
    "微博", "博文", "视频", "超话", "热搜", "话题", "网页链接", "链接",
    "全文", "展开", "发布", "转发", "评论", "点赞", "置顶", "分享",
    "直播", "推荐", "关注", "粉丝", "正文", "内容", "客户端", "来自",
    "今天", "今日", "刚刚", "刚才", "一下", "一个", "一些", "这个",
    "那个", "我们", "你们", "他们",
}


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
    cache_version: int = 1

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
        joblib.dump(vectorizer, vectorizer_file)
        names_file.write_text(
            json.dumps(feature_names, ensure_ascii=False),
            encoding="utf-8",
        )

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
        return token.strip().strip("'\"")
        # Simple normalization without regex dependency

    def _is_low_value_token(self, token: str) -> bool:
        """Check if token is low-value and should be filtered."""
        if not token:
            return True
        if token.lower() in LOW_VALUE_TOKEN_SET:
            return True
        if token in TFIDF_QUERY_KEYWORD_STOPWORDS:
            return True
        if len(token) == 1 and not token.isalnum():
            return True
        return False

    def _filter_tokens(self, tokens: list[str]) -> list[str]:
        """Filter tokens."""
        return [t for t in tokens if t and not self._is_low_value_token(t)]

    def _tokenize_for_tfidf(self, text: str) -> str:
        """Tokenize text for TF-IDF input."""
        tokens = jieba.lcut(text)
        filtered = self._filter_tokens(tokens)
        # Remove query keywords
        result = [t for t in filtered if t not in TFIDF_QUERY_KEYWORD_STOPWORDS and t.lower() not in TFIDF_QUERY_KEYWORD_STOPWORDS]
        return " ".join(result)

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

    Returns:
        Tuple of (feature_matrix, feature_names, metadata, vectorizer, svd_model)
    """
    text = df.get("content_all", pd.Series("", index=df.index)).fillna("").astype(str)

    # Tokenize
    def tokenize(t):
        tokens = jieba.lcut(t)
        filtered = [x for x in tokens if x and x not in TFIDF_QUERY_KEYWORD_STOPWORDS and x.lower() not in TFIDF_QUERY_KEYWORD_STOPWORDS]
        return " ".join(filtered)

    tokenized_text = text.map(tokenize)

    if fit:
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
        X_tfidf = vectorizer.fit_transform(tokenized_text)

        if use_svd:
            n_components = min(svd_components, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1)
            if n_components >= 1:
                svd = TruncatedSVD(n_components=n_components, random_state=42)
                X_svd = svd.fit_transform(X_tfidf)
            else:
                svd = None
                X_svd = None
    else:
        if vectorizer is None:
            raise ValueError("vectorizer must be provided when fit=False")
        X_tfidf = vectorizer.transform(tokenized_text)

        if use_svd and svd is not None:
            X_svd = svd.transform(X_tfidf)
        else:
            X_svd = None

    # Build feature names
    feature_names = [f"tfidf__word__{n}" for n in vectorizer.get_feature_names_out()]

    metadata = {"tfidf_vocabulary_size": len(feature_names)}

    # Combine features
    if use_svd and X_svd is not None:
        X_combined = sparse.hstack([X_tfidf, sparse.csr_matrix(X_svd)], format="csr")
        feature_names.extend([f"tfidf__svd__{i:02d}" for i in range(X_svd.shape[1])])
        metadata["svd_components"] = X_svd.shape[1]
    else:
        X_combined = X_tfidf

    return X_combined, feature_names, metadata, vectorizer, svd


# Register the feature group
register_feature_group(TfidfFeatureGroup)
