"""LDA模型缓存管理器

用于保存和加载LDA模型，避免重复训练。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class LDACache:
    """LDA模型缓存管理器"""

    def __init__(self, cache_dir: Path | str | None = None):
        """初始化缓存管理器

        Args:
            cache_dir: 缓存目录，默认为 experiments/cache/lda
        """
        if cache_dir is None:
            cache_dir = Path("d:/LearningResources/毕业论文/experiments/cache/lda")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _compute_cache_key(
        self,
        data_hash: str,
        n_topics: int,
        max_features: int,
        min_df: int,
        max_df: float,
    ) -> str:
        """计算缓存键

        Args:
            data_hash: 数据集的哈希值
            n_topics: Topic数量
            max_features: 最大特征数
            min_df: 最小文档频率
            max_df: 最大文档频率

        Returns:
            缓存键字符串
        """
        key_parts = [
            data_hash,
            str(n_topics),
            str(max_features),
            str(min_df),
            str(max_df),
        ]
        key_string = "_".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()

    def _get_cache_paths(self, cache_key: str) -> tuple[Path, Path, Path, Path]:
        """获取缓存文件路径

        Args:
            cache_key: 缓存键

        Returns:
            (vectorizer_path, lda_model_path, metadata_path, words_path)
        """
        vectorizer_path = self.cache_dir / f"{cache_key}_vectorizer.joblib"
        lda_model_path = self.cache_dir / f"{cache_key}_lda_model.joblib"
        metadata_path = self.cache_dir / f"{cache_key}_metadata.json"
        words_path = self.cache_dir / f"{cache_key}_words.json"
        return vectorizer_path, lda_model_path, metadata_path, words_path

    def load(
        self,
        data_hash: str,
        n_topics: int,
        max_features: int,
        min_df: int,
        max_df: float,
    ) -> dict[str, Any] | None:
        """尝试加载缓存的LDA模型

        Args:
            data_hash: 数据集的哈希值
            n_topics: Topic数量
            max_features: 最大特征数
            min_df: 最小文档频率
            max_df: 最大文档频率

        Returns:
            包含count_vectorizer, lda_model, topic_words, ai_topic_indices的字典，如果缓存不存在则返回None
        """
        cache_key = self._compute_cache_key(
            data_hash, n_topics, max_features, min_df, max_df
        )
        vectorizer_path, lda_model_path, metadata_path, words_path = self._get_cache_paths(
            cache_key
        )

        if not all(p.exists() for p in [vectorizer_path, lda_model_path, metadata_path, words_path]):
            return None

        try:
            count_vectorizer = joblib.load(vectorizer_path)
            lda_model = joblib.load(lda_model_path)

            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            with open(words_path, 'r', encoding='utf-8') as f:
                topic_words = json.load(f)

            return {
                "count_vectorizer": count_vectorizer,
                "lda_model": lda_model,
                "topic_words": topic_words,
                "ai_topic_indices": set(metadata.get("ai_topic_indices", [])),
                "cache_key": cache_key,
            }
        except Exception as e:
            print(f"Warning: Failed to load LDA cache: {e}")
            return None

    def save(
        self,
        cache_key: str,
        count_vectorizer: Any,
        lda_model: Any,
        topic_words: list[list[str]],
        ai_topic_indices: set[int],
    ) -> bool:
        """保存LDA模型到缓存

        Args:
            cache_key: 缓存键
            count_vectorizer: CountVectorizer模型
            lda_model: LDA模型
            topic_words: 每个topic的关键词列表
            ai_topic_indices: AI相关topic的索引集合

        Returns:
            是否保存成功
        """
        vectorizer_path, lda_model_path, metadata_path, words_path = self._get_cache_paths(
            cache_key
        )

        try:
            joblib.dump(count_vectorizer, vectorizer_path)
            joblib.dump(lda_model, lda_model_path)

            metadata = {
                "ai_topic_indices": list(ai_topic_indices),
            }
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False)

            with open(words_path, 'w', encoding='utf-8') as f:
                json.dump(topic_words, f, ensure_ascii=False)

            return True
        except Exception as e:
            print(f"Warning: Failed to save LDA cache: {e}")
            return False


def compute_data_hash(df: pd.DataFrame) -> str:
    """计算数据集的哈希值

    Args:
        df: DataFrame

    Returns:
        哈希值字符串
    """
    content_hash = hashlib.md5()
    if "content_all" in df.columns:
        for text in df["content_all"].astype(str):
            content_hash.update(text.encode())
    return content_hash.hexdigest()


__all__ = ["LDACache", "compute_data_hash"]
