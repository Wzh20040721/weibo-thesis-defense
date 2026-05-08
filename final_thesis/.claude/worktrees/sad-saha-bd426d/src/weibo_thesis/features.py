from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jieba
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .time_features import build_time_feature_frame
from .paths import project_paths

AI_TERMS = ["人工智能", "AI", "大模型", "机器人", "算法", "智能"]
POSITIVE_HINTS = ["厉害", "突破", "喜欢", "惊艳", "好用"]
NEGATIVE_HINTS = ["焦虑", "担忧", "风险", "失业", "害怕"]
SENTENCE_DELIMITERS = r"[。！？!?；;\n]"
PUNCTUATION_PATTERN = r"[，。！？；：,.!?;:、…—·（）()\[\]【】《》“”\"'《》]"
TOKEN_STRIP_PATTERN = re.compile(r"^[\W_]+|[\W_]+$")
PURE_PUNCT_OR_SYMBOL_PATTERN = re.compile(r"^[^\w\u4e00-\u9fff]+$")
PURE_DIGIT_PATTERN = re.compile(r"^\d+(?:\.\d+)?$")

BASE_FEATURE_COLUMNS = ["dayofweek", "is_am", "is_weekend"]
WORD_TEXT_MAX_FEATURES = 1000
WORD_TEXT_MIN_DF = 50
WORD_TEXT_MAX_DF = 0.9
TEXT_SVD_COMPONENTS = 20

# The dataset is collected by querying "人工智能" (often also written as "AI").
# To avoid the query keyword dominating TF-IDF features and downstream SHAP
# explanations, we remove these terms only from the TF-IDF input text while
# keeping them in the tokenized text used by other handcrafted features.
TFIDF_QUERY_KEYWORD_STOPWORDS: set[str] = {"人工智能", "AI", "ai"}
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
    "is_holiday",
]

SENTIMENT_FEATURE_COLUMNS = [
    "sentiment_score",
    "sentiment_index_daily",
    "sentiment_index_monthly_mean",
]

AI_TOKEN_WHITELIST = {
    "ai",
    "aigc",
    "agent",
    "chatgpt",
    "deepseek",
    "gpt",
    "llm",
    "人工智能",
    "大模型",
    "多模态",
    "机器人",
    "智能",
    "智能体",
    "机器学习",
    "模型",
    "算法",
    "算力",
    "生成式",
    "自动驾驶",
}

LOW_VALUE_TOKEN_SET = {
    "微博",
    "博文",
    "视频",
    "超话",
    "热搜",
    "话题",
    "网页链接",
    "链接",
    "全文",
    "展开",
    "发布",
    "转发",
    "评论",
    "点赞",
    "置顶",
    "分享",
    "直播",
    "推荐",
    "关注",
    "粉丝",
    "正文",
    "内容",
    "客户端",
    "来自",
    "今天",
    "今日",
    "刚刚",
    "刚才",
    "一下",
    "一个",
    "一些",
    "这个",
    "那个",
    "我们",
    "你们",
    "他们",
}

ITERATIVE_REVIEW_LOW_VALUE_SET = {
    "平台词",
    "应用",
    "场景",
    "能力",
    "功能",
    "产品",
    "服务",
    "工具",
    "系统",
    "技术",
    "可以",
    "通过",
    "提供",
    "平台",
}


@dataclass(frozen=True)
class FeaturePack:
    X_a: sparse.csr_matrix
    X_ab: sparse.csr_matrix
    vectorizer: Any
    extra_feature_names: list[str]
    feature_names_a: list[str]
    feature_names_ab: list[str]
    X_d: sparse.csr_matrix | None = None
    text_svd: Any | None = None
    feature_names_d: list[str] | None = None


def _space_tokenizer(text: str) -> list[str]:
    return text.split()


@dataclass
class WordTextVectorizer:
    max_features: int = WORD_TEXT_MAX_FEATURES
    min_df: int = WORD_TEXT_MIN_DF
    max_df: float = WORD_TEXT_MAX_DF
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    word_vectorizer: TfidfVectorizer | None = None

    @property
    def fitted_vocabulary_size(self) -> int:
        if self.word_vectorizer is None:
            return 0
        return len(self.word_vectorizer.get_feature_names_out())

    def _effective_min_df(self, document_count: int) -> int:
        return self.min_df if document_count >= self.min_df else 1

    def _effective_max_df(self, document_count: int) -> float:
        return self.max_df if document_count > 1 else 1.0

    def _build_vectorizer(self, document_count: int) -> TfidfVectorizer:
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

    def fit(self, word_text: pd.Series) -> WordTextVectorizer:
        self.word_vectorizer = self._build_vectorizer(len(word_text))
        self.word_vectorizer.fit(word_text)
        return self

    def transform(self, word_text: pd.Series) -> sparse.csr_matrix:
        if self.word_vectorizer is None:
            raise ValueError("word_vectorizer must be fitted before transform")
        return self.word_vectorizer.transform(word_text)

    def fit_transform(self, word_text: pd.Series) -> sparse.csr_matrix:
        self.fit(word_text)
        return self.transform(word_text)

    def get_feature_names_out(self) -> np.ndarray:
        if self.word_vectorizer is None:
            return np.asarray([], dtype=object)
        word_names = [
            f"tfidf__word__{name}" for name in self.word_vectorizer.get_feature_names_out().tolist()
        ]
        return np.asarray(word_names, dtype=object)


def _safe_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value)


def _normalize_token(token: str) -> str:
    cleaned = TOKEN_STRIP_PATTERN.sub("", token.strip())
    return cleaned


def _is_ai_token(token: str) -> bool:
    normalized = _normalize_token(token)
    return normalized in AI_TOKEN_WHITELIST or normalized.lower() in AI_TOKEN_WHITELIST


def _is_low_value_token(token: str) -> bool:
    normalized = _normalize_token(token)
    if not normalized:
        return True
    if _is_ai_token(normalized):
        return False
    if PURE_PUNCT_OR_SYMBOL_PATTERN.fullmatch(normalized):
        return True
    if PURE_DIGIT_PATTERN.fullmatch(normalized):
        return True
    if normalized in LOW_VALUE_TOKEN_SET or normalized.lower() in LOW_VALUE_TOKEN_SET:
        return True
    if len(normalized) == 1:
        return True
    return False


def _filter_tokens(tokens: list[str]) -> list[str]:
    return [_normalize_token(token) for token in tokens if not _is_low_value_token(token)]


def _tokenized_text(series: pd.Series) -> pd.Series:
    return series.fillna("").map(_safe_text).map(
        lambda text: " ".join(_filter_tokens(jieba.lcut(text)))
    )


def _default_vectorizer() -> WordTextVectorizer:
    return WordTextVectorizer()


def _vectorizer_signature(vectorizer: object | None) -> dict[str, Any]:
    if vectorizer is None:
        return {"kind": "none"}
    if isinstance(vectorizer, WordTextVectorizer):
        return {
            "kind": "word_only",
            "word_max_features": vectorizer.max_features,
            "word_min_df": vectorizer.min_df,
            "word_max_df": vectorizer.max_df,
            "word_ngram_range": list(vectorizer.ngram_range),
            "word_sublinear_tf": vectorizer.sublinear_tf,
            "fitted_vocabulary_size": vectorizer.fitted_vocabulary_size,
        }
    return {
        "kind": type(vectorizer).__name__,
        "max_features": getattr(vectorizer, "max_features", None),
        "ngram_range": list(getattr(vectorizer, "ngram_range", ())),
        "analyzer": getattr(vectorizer, "analyzer", None),
        "vocabulary_size": len(getattr(vectorizer, "vocabulary_", {}) or {}),
    }


def _dataframe_fingerprint(df: pd.DataFrame) -> str:
    normalized = df.copy()
    normalized = normalized.reindex(sorted(normalized.columns), axis=1)
    for column in normalized.columns:
        if pd.api.types.is_object_dtype(normalized[column]) or pd.api.types.is_string_dtype(
            normalized[column]
        ):
            normalized[column] = normalized[column].fillna("").map(_safe_text)
    hashed = pd.util.hash_pandas_object(normalized, index=True, categorize=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _resolve_cache_dir(cache_dir: str | Path | None, cache_key: str | None) -> Path | None:
    if cache_dir is None:
        return None
    resolved = Path(cache_dir)
    if cache_key:
        resolved = resolved / cache_key
    return resolved


def _cache_metadata(
    *,
    df: pd.DataFrame,
    fit: bool,
    vectorizer: object | None,
    text_svd: object | None,
    build_d: bool,
    cache_key: str | None,
) -> dict[str, Any]:
    svd_components_hash = None
    if text_svd is not None and hasattr(text_svd, "components_"):
        try:
            blob = np.asarray(getattr(text_svd, "components_")).tobytes()
            svd_components_hash = hashlib.sha256(blob).hexdigest()
        except Exception:
            svd_components_hash = None
    return {
        # Bump this whenever feature construction logic changes.
        "cache_version": 5,
        "fit": bool(fit),
        "build_d": bool(build_d),
        "cache_key": cache_key,
        "data_fingerprint": _dataframe_fingerprint(df),
        "vectorizer_signature": _vectorizer_signature(vectorizer),
        "text_svd": {
            "kind": type(text_svd).__name__ if text_svd is not None else "none",
            "n_components": getattr(text_svd, "n_components", None),
            "random_state": getattr(text_svd, "random_state", None),
            "components_hash": svd_components_hash,
        },
    }


def _load_cached_feature_pack(
    cache_path: Path | None,
    metadata: dict[str, Any],
) -> FeaturePack | None:
    if cache_path is None:
        return None
    metadata_path = cache_path / "metadata.json"
    pack_path = cache_path / "feature_pack.joblib"
    if not metadata_path.exists() or not pack_path.exists():
        return None
    try:
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if cached_metadata != metadata:
        return None
    try:
        cached_pack = joblib.load(pack_path)
    except Exception:
        return None
    if not isinstance(cached_pack, FeaturePack):
        return None
    return cached_pack


def _save_cached_feature_pack(
    cache_path: Path | None,
    metadata: dict[str, Any],
    feature_pack: FeaturePack,
) -> None:
    if cache_path is None:
        return
    cache_path.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_path / "metadata.json"
    pack_path = cache_path / "feature_pack.joblib"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    joblib.dump(feature_pack, pack_path)


def _sentiment_cache_path(cache_root: str | Path | None) -> Path | None:
    if cache_root is None:
        return None
    return Path(cache_root) / "sentiment_by_mid.joblib"


def _normalize_mid_series(mid: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(mid, errors="coerce")
    rounded = numeric.round().astype("Int64")
    return rounded


def _build_sentiment_by_mid(*, cache_root: str | Path | None) -> dict[int, float]:
    cache_path = _sentiment_cache_path(cache_root)
    if cache_path is not None and cache_path.exists():
        try:
            cached = joblib.load(cache_path)
            if isinstance(cached, dict) and cached:
                return {int(k): float(v) for k, v in cached.items()}
        except Exception:
            pass

    root = Path(__file__).resolve().parents[3]
    sentiment_dir = (
        root
        / "æ•°æ®"
        / "ä¸­æ–‡å¾®åšæƒ…æ„Ÿåˆ†æžç»“æžœ"
        / "ä¸­æ–‡å¾®åšæƒ…æ„Ÿåˆ†æžç»“æžœï¼ˆéžæ—¥åº¦ï¼‰"
    )
    paths = project_paths()
    sentiment_dir = paths.root / "数据" / "中文微博情感分析结果" / "中文微博情感分析结果（非日度）"
    if not sentiment_dir.exists():
        return {}

    mapping: dict[int, float] = {}
    for path in sorted(sentiment_dir.glob("*.xlsx")):
        try:
            df = pd.read_excel(path, engine="openpyxl")
        except Exception:
            continue
        if "mid" in df.columns and "情感分数" in df.columns:
            mids = _normalize_mid_series(df["mid"])
            scores = pd.to_numeric(df["情感分数"], errors="coerce")
            for mid_value, score_value in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
                if pd.isna(mid_value) or pd.isna(score_value):
                    continue
                mapping[int(mid_value)] = float(score_value)
            continue
        if "mid" not in df.columns or "æƒ…æ„Ÿåˆ†æ•°" not in df.columns:
            continue
        mids = _normalize_mid_series(df["mid"])
        scores = pd.to_numeric(df["æƒ…æ„Ÿåˆ†æ•°"], errors="coerce")
        for mid_value, score_value in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
            if pd.isna(mid_value) or pd.isna(score_value):
                continue
            mapping[int(mid_value)] = float(score_value)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(mapping, cache_path)
        except Exception:
            pass
    return mapping


def _daily_sentiment_index_frame() -> pd.DataFrame:
    root = Path(__file__).resolve().parents[3]
    daily_csv = (
        root
        / "æ•°æ®"
        / "ä¸­æ–‡å¾®åšæƒ…æ„Ÿåˆ†æžç»“æžœ"
        / "ä¸­æ–‡å¾®åšæ—¥åº¦æƒ…æ„Ÿåˆ†æžç»“æžœ"
        / "æ—¥åº¦æƒ…æ„Ÿåˆ†æž_æ€»ä½“ç»“æžœ.csv"
    )
    # Normalize the path in case the source file was authored with mojibake literals.
    daily_csv = (
        root
        / "数据"
        / "中文微博情感分析结果"
        / "中文微博日度情感分析结果"
        / "日度情感分析_总体结果.csv"
    )
    # Final override with explicit unicode escapes (robust across consoles/editors).
    daily_csv = (
        root
        / "\u6570\u636e"
        / "\u4e2d\u6587\u5fae\u535a\u60c5\u611f\u5206\u6790\u7ed3\u679c"
        / "\u4e2d\u6587\u5fae\u535a\u65e5\u5ea6\u60c5\u611f\u5206\u6790\u7ed3\u679c"
        / "\u65e5\u5ea6\u60c5\u611f\u5206\u6790_\u603b\u4f53\u7ed3\u679c.csv"
    )
    paths = project_paths()
    daily_csv = Path(getattr(paths, "sentiment_daily_csv", daily_csv))
    if not daily_csv.exists():
        return pd.DataFrame(columns=["date", "sentiment_index_daily", "sentiment_index_monthly_mean"])
    frame = pd.read_csv(daily_csv, encoding="utf-8-sig")

    date_col = next((c for c in frame.columns if "日期" in str(c)), None)
    index_col = next((c for c in frame.columns if "情感指数" in str(c)), None)
    # Re-detect columns using explicit unicode escapes (robust across consoles/editors).
    date_col = next((c for c in frame.columns if "\u65e5\u671f" in str(c)), None)
    index_col = next((c for c in frame.columns if "\u60c5\u611f\u6307\u6570" in str(c)), None)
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
    monthly = (
        frame.groupby(["year", "month"], dropna=False)["sentiment_index_daily"]
        .mean()
        .reset_index()
        .rename(columns={"sentiment_index_daily": "sentiment_index_monthly_mean"})
    )
    merged = frame.merge(monthly, on=["year", "month"], how="left")
    return merged[["date", "sentiment_index_daily", "sentiment_index_monthly_mean"]]
    date_col = "æ—¥æœŸ"
    index_col = "æ—¥åº¦æƒ…æ„ŸæŒ‡æ•°"
    if date_col not in frame.columns or index_col not in frame.columns:
        return pd.DataFrame(columns=["date", "sentiment_index_daily", "sentiment_index_monthly_mean"])

    frame = frame[[date_col, index_col]].copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame[index_col] = pd.to_numeric(frame[index_col], errors="coerce")
    frame = frame.dropna(subset=[date_col, index_col]).copy()
    frame["date"] = frame[date_col].dt.strftime("%Y-%m-%d")
    frame["year"] = frame[date_col].dt.year.astype(int)
    frame["month"] = frame[date_col].dt.month.astype(int)
    frame["sentiment_index_daily"] = frame[index_col].astype(float)
    monthly = (
        frame.groupby(["year", "month"], dropna=False)["sentiment_index_daily"]
        .mean()
        .reset_index()
        .rename(columns={"sentiment_index_daily": "sentiment_index_monthly_mean"})
    )
    merged = frame.merge(monthly, on=["year", "month"], how="left")
    return merged[["date", "sentiment_index_daily", "sentiment_index_monthly_mean"]]


def _sentiment_feature_frame(df: pd.DataFrame, *, cache_root: str | Path | None) -> pd.DataFrame:
    mid_map = _build_sentiment_by_mid(cache_root=cache_root)
    mids = _normalize_mid_series(df.get("mid", pd.Series([pd.NA] * len(df), index=df.index)))
    sentiment_score = mids.map(mid_map).astype(float)

    daily = _daily_sentiment_index_frame()
    if daily.empty:
        sentiment_index_daily = pd.Series([np.nan] * len(df), index=df.index, dtype=float)
        sentiment_index_monthly = pd.Series([np.nan] * len(df), index=df.index, dtype=float)
    else:
        date_series = df.get("date")
        if date_series is None:
            publish_time = pd.to_datetime(
                df.get("publish_time", pd.Series([pd.NaT] * len(df), index=df.index)),
                errors="coerce",
            )
            date_series = publish_time.dt.strftime("%Y-%m-%d")
        date_series = date_series.fillna("").astype(str)
        daily_map = dict(zip(daily["date"], daily["sentiment_index_daily"]))
        monthly_map = dict(zip(daily["date"], daily["sentiment_index_monthly_mean"]))
        sentiment_index_daily = date_series.map(daily_map).astype(float)
        sentiment_index_monthly = date_series.map(monthly_map).astype(float)

    sentiment_frame = pd.DataFrame(
        {
            "sentiment_score": sentiment_score,
            "sentiment_index_daily": sentiment_index_daily,
            "sentiment_index_monthly_mean": sentiment_index_monthly,
        },
        index=df.index,
    )
    for col in sentiment_frame.columns:
        sentiment_frame[col] = sentiment_frame[col].fillna(sentiment_frame[col].mean())
    return sentiment_frame


def _build_text_svd(
    *,
    X_text: sparse.csr_matrix,
    fit: bool,
    svd_model: Any | None,
) -> tuple[Any, np.ndarray]:
    if fit:
        max_components = int(getattr(X_text, "shape", (0, 0))[1])
        n_components = max(1, min(int(TEXT_SVD_COMPONENTS), max_components - 1))
        svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        components = svd_model.fit_transform(X_text)
        return svd_model, np.asarray(components, dtype=float)
    if svd_model is None:
        raise ValueError("svd_model must be provided when fit=False for feature set D")
    components = svd_model.transform(X_text)
    return svd_model, np.asarray(components, dtype=float)


def build_feature_set_d(
    *,
    X_text: sparse.csr_matrix,
    X_ab: sparse.csr_matrix,
    df: pd.DataFrame,
    fit: bool,
    svd_model: Any | None,
    cache_root: str | Path | None,
) -> tuple[sparse.csr_matrix, Any, list[str]]:
    sentiment = _sentiment_feature_frame(df, cache_root=cache_root)
    sentiment_matrix = sparse.csr_matrix(sentiment[SENTIMENT_FEATURE_COLUMNS].to_numpy(dtype=float))

    is_am = pd.to_numeric(df.get("is_am", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    is_weekend = (
        pd.to_numeric(df.get("is_weekend", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    )
    is_holiday = (
        pd.to_numeric(df.get("is_holiday", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    )
    time_interactions = np.column_stack(
        [
            is_am * is_weekend,
            is_am * is_holiday,
            is_weekend * is_holiday,
            is_am * is_weekend * is_holiday,
        ]
    ).astype(float)
    time_interaction_names = [
        "d__is_am_x_is_weekend",
        "d__is_am_x_is_holiday",
        "d__is_weekend_x_is_holiday",
        "d__is_am_x_is_weekend_x_is_holiday",
    ]
    time_interaction_matrix = sparse.csr_matrix(time_interactions)

    svd_model, svd_components = _build_text_svd(X_text=X_text, fit=fit, svd_model=svd_model)
    svd_names = [f"svd__pc{i:02d}" for i in range(1, svd_components.shape[1] + 1)]
    svd_matrix = sparse.csr_matrix(svd_components)

    svd_time_blocks: list[np.ndarray] = []
    svd_time_names: list[str] = []
    for time_name, time_vector in (
        ("is_am", is_am),
        ("is_weekend", is_weekend),
        ("is_holiday", is_holiday),
    ):
        svd_time_blocks.append(svd_components * time_vector.reshape(-1, 1))
        svd_time_names.extend(
            [
                f"svd_x_time__pc{i:02d}_x_{time_name}"
                for i in range(1, svd_components.shape[1] + 1)
            ]
        )
    svd_time_matrix = sparse.csr_matrix(np.hstack(svd_time_blocks).astype(float))

    X_d = sparse.hstack(
        [
            X_ab,
            sentiment_matrix,
            time_interaction_matrix,
            svd_matrix,
            svd_time_matrix,
        ],
        format="csr",
    )
    feature_names_d = (
        [f"d__{name}" for name in SENTIMENT_FEATURE_COLUMNS]
        + time_interaction_names
        + svd_names
        + svd_time_names
    )
    return X_d, svd_model, feature_names_d


def _build_text_matrix(
    vectorizer: object,
    *,
    word_text: pd.Series,
    fit: bool,
) -> sparse.csr_matrix:
    if isinstance(vectorizer, WordTextVectorizer):
        if fit:
            return vectorizer.fit_transform(word_text)
        return vectorizer.transform(word_text)

    if fit:
        return vectorizer.fit_transform(word_text)
    return vectorizer.transform(word_text)


def _text_feature_names(vectorizer: object) -> list[str]:
    if isinstance(vectorizer, WordTextVectorizer):
        return vectorizer.get_feature_names_out().tolist()
    return [f"tfidf__{name}" for name in vectorizer.get_feature_names_out().tolist()]


def export_vocabulary_review(vectorizer: object, output_path: str | Path) -> Path:
    terms = [
        name.removeprefix("tfidf__word__")
        for name in _text_feature_names(vectorizer)
        if name.startswith("tfidf__word__")
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"term": terms}).to_csv(output, index=False, encoding="utf-8-sig")
    return output


def _review_vocabulary_terms(terms: list[str]) -> list[str]:
    removed: list[str] = []
    for term in terms:
        normalized = _normalize_token(term)
        parts = [part for part in normalized.split() if part]
        if not normalized:
            removed.append(term)
            continue
        if _is_ai_token(normalized):
            continue
        if normalized in ITERATIVE_REVIEW_LOW_VALUE_SET:
            removed.append(term)
            continue
        if any(part in ITERATIVE_REVIEW_LOW_VALUE_SET for part in parts):
            removed.append(term)
            continue
        if len(parts) == 2 and parts[0] == parts[1]:
            removed.append(term)
            continue
    return sorted(set(removed))


def _tokenized_text_with_extra_stopwords(
    series: pd.Series,
    extra_stopwords: set[str] | None = None,
) -> pd.Series:
    extra_stopwords = {word.lower() for word in (extra_stopwords or set())}

    def tokenize(text: str) -> str:
        filtered = _filter_tokens(jieba.lcut(text))
        if not extra_stopwords:
            return " ".join(filtered)
        return " ".join(
            token for token in filtered if token.lower() not in extra_stopwords and token not in extra_stopwords
        )

    return series.fillna("").map(_safe_text).map(tokenize)


def _prefiltered_token_lists(series: pd.Series) -> list[list[str]]:
    text_series = series.fillna("").map(_safe_text)
    return [_filter_tokens(jieba.lcut(text)) for text in text_series.tolist()]


def run_iterative_vocabulary_review(
    text_series: pd.Series,
    *,
    output_dir: str | Path,
    max_features: int = WORD_TEXT_MAX_FEATURES,
    max_rounds: int = 10,
    reviewer: Callable[[list[str]], list[str]] | None = None,
) -> list[dict[str, Any]]:
    reviewer = reviewer or _review_vocabulary_terms
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Keep the vocabulary review consistent with the main TF-IDF construction.
    cumulative_stopwords: set[str] = set(TFIDF_QUERY_KEYWORD_STOPWORDS)
    history: list[dict[str, Any]] = []
    base_token_lists = _prefiltered_token_lists(text_series)

    for round_index in range(1, max_rounds + 1):
        lowered_stopwords = {word.lower() for word in cumulative_stopwords}
        tokenized_text = pd.Series(
            [
                " ".join(
                    token
                    for token in tokens
                    if token not in cumulative_stopwords and token.lower() not in lowered_stopwords
                )
                for tokens in base_token_lists
            ]
        )
        vectorizer = WordTextVectorizer(
            max_features=max_features,
            min_df=1,
            max_df=1.0,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        vectorizer.fit(tokenized_text)
        terms = [
            name.removeprefix("tfidf__word__")
            for name in vectorizer.get_feature_names_out().tolist()
            if name.startswith("tfidf__word__")
        ]
        removed_terms = [term for term in reviewer(terms) if term in terms]
        cumulative_stopwords.update(removed_terms)

        csv_path = output_path / f"iteration_{round_index:02d}_vocabulary.csv"
        pd.DataFrame({"term": terms, "removed_in_this_round": [term in removed_terms for term in terms]}).to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        history.append(
            {
                "iteration": round_index,
                "vocabulary_path": str(csv_path),
                "terms": terms,
                "removed_terms": removed_terms,
                "cumulative_stopwords": sorted(cumulative_stopwords),
            }
        )

        if not removed_terms:
            break

    (output_path / "iteration_summary.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return history


def _extra_feature_frame(
    df: pd.DataFrame,
    *,
    text: pd.Series | None = None,
    tokenized_text: pd.Series | None = None,
) -> pd.DataFrame:
    text = (
        text
        if text is not None
        else df.get("content_all", pd.Series("", index=df.index)).fillna("").map(_safe_text)
    )
    tokenized_text = tokenized_text if tokenized_text is not None else _tokenized_text(text)

    features = build_time_feature_frame(df)
    features["text_length"] = text.str.len().astype(float)
    features["question_count"] = text.str.count(r"\?") + text.str.count("？")
    features["exclaim_count"] = text.str.count(r"!") + text.str.count("！")
    sentence_delimiter_counts = text.str.count(SENTENCE_DELIMITERS)
    features["sentence_count"] = sentence_delimiter_counts.add(1).clip(lower=1).astype(float)
    features["avg_sentence_length"] = (
        features["text_length"] / features["sentence_count"].replace(0, 1.0)
    )
    features["punctuation_count"] = text.str.count(PUNCTUATION_PATTERN).astype(float)
    features["punctuation_density"] = (
        features["punctuation_count"] / features["text_length"].replace(0, 1.0)
    )
    features["has_link"] = text.str.contains(r"https?://|网页链接", regex=True).fillna(False).astype(int)
    features["mention_count"] = text.str.count(r"@")
    features["topic_count"] = text.str.count(r"#").floordiv(2)
    features["digit_count"] = text.str.count(r"\d")

    token_lists = tokenized_text.str.split()
    features["token_count"] = token_lists.map(len)
    features["type_token_ratio"] = token_lists.map(
        lambda tokens: len(set(tokens)) / len(tokens) if tokens else 0.0
    )
    features["ai_term_count"] = text.map(lambda value: sum(1 for term in AI_TERMS if term in value))
    features["positive_hint_count"] = text.map(
        lambda value: sum(1 for term in POSITIVE_HINTS if term in value)
    )
    features["negative_hint_count"] = text.map(
        lambda value: sum(1 for term in NEGATIVE_HINTS if term in value)
    )
    return features


def build_feature_sets(
    df: pd.DataFrame,
    fit: bool = True,
    vectorizer: object | None = None,
    text_svd: Any | None = None,
    *,
    cache_dir: str | Path | None = None,
    cache_key: str | None = None,
    build_d: bool = False,
) -> FeaturePack:
    cache_path = _resolve_cache_dir(cache_dir, cache_key)
    metadata = _cache_metadata(
        df=df,
        fit=fit,
        vectorizer=vectorizer,
        text_svd=text_svd,
        build_d=build_d,
        cache_key=cache_key,
    )
    cached_pack = _load_cached_feature_pack(cache_path, metadata)
    if cached_pack is not None:
        if not fit and vectorizer is not None:
            return FeaturePack(
                X_a=cached_pack.X_a,
                X_ab=cached_pack.X_ab,
                X_d=cached_pack.X_d if build_d else None,
                vectorizer=vectorizer,
                text_svd=text_svd if build_d else None,
                extra_feature_names=cached_pack.extra_feature_names,
                feature_names_a=cached_pack.feature_names_a,
                feature_names_ab=cached_pack.feature_names_ab,
                feature_names_d=cached_pack.feature_names_d if build_d else None,
            )
        return cached_pack

    raw_text = df.get("content_all", pd.Series("", index=df.index)).fillna("").map(_safe_text)

    # Tokenize once per row, then derive two views:
    # 1) full tokenized text for handcrafted features
    # 2) TF-IDF tokenized text excluding query keywords (interpretability guard)
    base_token_lists = _prefiltered_token_lists(raw_text)
    text = pd.Series((" ".join(tokens) for tokens in base_token_lists), index=df.index)
    if TFIDF_QUERY_KEYWORD_STOPWORDS:
        lowered_stopwords = {word.lower() for word in TFIDF_QUERY_KEYWORD_STOPWORDS}
        tfidf_text = pd.Series(
            (
                " ".join(
                    token
                    for token in tokens
                    if token not in TFIDF_QUERY_KEYWORD_STOPWORDS
                    and token.lower() not in lowered_stopwords
                )
                for tokens in base_token_lists
            ),
            index=df.index,
        )
    else:
        tfidf_text = text
    if fit:
        vectorizer = vectorizer or _default_vectorizer()
        X_text = _build_text_matrix(vectorizer, word_text=tfidf_text, fit=True)
    else:
        if vectorizer is None:
            raise ValueError("vectorizer must be provided when fit=False")
        X_text = _build_text_matrix(vectorizer, word_text=tfidf_text, fit=False)

    features = _extra_feature_frame(df, text=raw_text, tokenized_text=text)
    base_matrix = sparse.csr_matrix(features[BASE_FEATURE_COLUMNS].to_numpy(dtype=float))
    extra_matrix = sparse.csr_matrix(features[EXTRA_FEATURE_COLUMNS].to_numpy(dtype=float))
    X_a = sparse.hstack([X_text, base_matrix], format="csr")
    X_ab = sparse.hstack([X_text, base_matrix, extra_matrix], format="csr")

    text_feature_names = _text_feature_names(vectorizer)
    feature_names_a = text_feature_names + [f"meta__{column}" for column in BASE_FEATURE_COLUMNS]
    feature_names_ab = feature_names_a + [f"extra__{column}" for column in EXTRA_FEATURE_COLUMNS]

    X_d: sparse.csr_matrix | None = None
    feature_names_d: list[str] | None = None
    if build_d:
        merged_df = df.copy()
        for col in features.columns:
            merged_df[col] = features[col]
        X_d, text_svd, d_feature_names = build_feature_set_d(
            X_text=X_text,
            X_ab=X_ab,
            df=merged_df,
            fit=fit,
            svd_model=text_svd,
            cache_root=cache_dir,
        )
        feature_names_d = feature_names_ab + d_feature_names

    feature_pack = FeaturePack(
        X_a=X_a,
        X_ab=X_ab,
        X_d=X_d,
        vectorizer=vectorizer,
        text_svd=text_svd,
        extra_feature_names=BASE_FEATURE_COLUMNS + EXTRA_FEATURE_COLUMNS,
        feature_names_a=feature_names_a,
        feature_names_ab=feature_names_ab,
        feature_names_d=feature_names_d,
    )
    _save_cached_feature_pack(cache_path, metadata, feature_pack)
    return feature_pack


__all__ = [
    "FeaturePack",
    "build_feature_set_d",
    "build_feature_sets",
    "export_vocabulary_review",
    "run_iterative_vocabulary_review",
]
