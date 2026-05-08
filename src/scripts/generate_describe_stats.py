"""Generate complete dataset with all features and labels.

This script creates a comprehensive dataset containing:
- Text features (text_length, punctuation, etc.)
- Time features (dayofweek, is_weekend, is_holiday, etc.)
- Statistical features (engagement metrics)
- Sentiment features (sentiment scores)
- Heat labels (is_hot, heat_score)
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weibo_thesis.features import (
    build_text_features,
    build_time_features,
    build_stat_features,
    build_sentiment_features,
)
from weibo_thesis.labeling import build_labels


def generate_full_dataset():
    """Generate complete dataset with all features and labels."""
    base_dir = Path(__file__).resolve().parents[2]
    data_path = base_dir / "data" / "cleaned" / "weibo_ai_cleaned.csv"
    output_dir = base_dir / "data" / "describe"
    
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nBuilding features...")
    
    text_result = build_text_features(df)
    text_df = pd.DataFrame(
        text_result.matrix.toarray(),
        columns=text_result.feature_names,
        index=df.index
    )
    print(f"  - Text features: {len(text_df.columns)} columns")
    
    time_result = build_time_features(df)
    time_df = pd.DataFrame(
        time_result.matrix.toarray(),
        columns=time_result.feature_names,
        index=df.index
    )
    print(f"  - Time features: {len(time_df.columns)} columns")
    
    stat_result = build_stat_features(df)
    stat_df = pd.DataFrame(
        stat_result.matrix.toarray(),
        columns=stat_result.feature_names,
        index=df.index
    )
    print(f"  - Stat features: {len(stat_df.columns)} columns")
    
    sentiment_result = build_sentiment_features(
        df,
        sentiment_dir=base_dir / "data" / "cleaned" / "sentiment"
    )
    sentiment_df = pd.DataFrame(
        sentiment_result.matrix.toarray(),
        columns=sentiment_result.feature_names,
        index=df.index
    )
    print(f"  - Sentiment features: {len(sentiment_df.columns)} columns")
    
    print("\nBuilding labels...")
    labeled_df, weights, threshold = build_labels(df)
    label_df = pd.DataFrame({
        "heat_score": labeled_df["heat_score"],
        "is_hot": labeled_df["is_hot"],
    })
    print(f"  - Label features: {len(label_df.columns)} columns")
    print(f"  - Hot samples: {labeled_df['is_hot'].sum()} ({labeled_df['is_hot'].mean()*100:.1f}%)")
    
    print("\nMerging all features and labels...")
    full_dataset = pd.concat([df, text_df, time_df, stat_df, sentiment_df, label_df], axis=1)
    print(f"Final dataset: {len(full_dataset)} rows, {len(full_dataset.columns)} columns")
    
    output_file = output_dir / "full_dataset_with_features_and_labels.csv"
    full_dataset.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\nSaved full dataset to: {output_file}")
    
    feature_columns = list(text_df.columns) + list(time_df.columns) + list(stat_df.columns) + list(sentiment_df.columns) + list(label_df.columns)
    feature_info = pd.DataFrame({
        "feature_name": feature_columns,
        "feature_group": (
            ["text"] * len(text_df.columns) +
            ["time"] * len(time_df.columns) +
            ["stat"] * len(stat_df.columns) +
            ["sentiment"] * len(sentiment_df.columns) +
            ["label"] * len(label_df.columns)
        )
    })
    feature_info_file = output_dir / "feature_columns.csv"
    feature_info.to_csv(feature_info_file, index=False, encoding="utf-8-sig")
    print(f"Saved feature column info to: {feature_info_file}")
    
    print(f"\nCompleted! Dataset saved to: {output_dir}")
    print(f"  - full_dataset_with_features_and_labels.csv: Complete dataset with all features")
    print(f"  - feature_columns.csv: List of all feature columns")


if __name__ == "__main__":
    generate_full_dataset()
