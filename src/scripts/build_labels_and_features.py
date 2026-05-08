"""Build labels and features for the cleaned data.

This script generates:
- Labels: Heat/popularity labels for posts (only mid and label columns)
- Features: All feature values for posts (only mid and feature columns)

Output structure:
  data/clean/
    ├── basic_clean.csv (input)
    ├── labels/
    │   └── labels_{basename}_{method}.csv
    └── features/
        └── features_{basename}_{feature_set}.csv
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weibo_thesis.data import load_basic_clean
from weibo_thesis.features import (
    build_text_features,
    build_time_features,
    build_stat_features,
    build_sentiment_features,
)
from weibo_thesis.labeling import build_labels


def build_labels_for_dataset(
    clean_csv_name: str = "basic_clean.csv",
    label_method: str = "hot_binary_v1",
    selection_quantile: float = 0.8,
    label_quantile: float = 0.8,
) -> pd.DataFrame:
    """Build labels for the dataset.
    
    Args:
        clean_csv_name: Name of the cleaned CSV file
        label_method: Label construction method
        selection_quantile: Top X% selected for weight calibration
        label_quantile: Top Y% labeled as hot
        
    Returns:
        DataFrame with mid, heat_score, and is_hot columns
    """
    print(f"Loading data: {clean_csv_name}")
    df = load_basic_clean(clean_csv_name)
    print(f"Loaded {len(df)} records")
    
    print(f"Building labels using method: {label_method}")
    labeled_df, weights, threshold = build_labels(
        df,
        selection_quantile=selection_quantile,
        label_quantile=label_quantile,
    )
    
    print(f"  - Selection quantile: {selection_quantile}")
    print(f"  - Label quantile: {label_quantile}")
    print(f"  - Heat threshold: {threshold:.6f}")
    print(f"  - Hot samples: {labeled_df['is_hot'].sum()} ({labeled_df['is_hot'].mean()*100:.1f}%)")
    print(f"  - Entropy weights: {weights}")
    
    labels_df = labeled_df[["mid", "heat_score", "is_hot"]].copy()
    
    return labels_df, weights, threshold


def build_features_for_dataset(
    clean_csv_name: str = "basic_clean.csv",
    feature_set: str = "base",
) -> pd.DataFrame:
    """Build features for the dataset.
    
    Args:
        clean_csv_name: Name of the cleaned CSV file
        feature_set: Feature set to build (only 'base' is supported currently)
        
    Returns:
        DataFrame with mid and all feature columns
    """
    print(f"Loading data: {clean_csv_name}")
    df = load_basic_clean(clean_csv_name)
    print(f"Loaded {len(df)} records")
    
    print(f"Building features for set: {feature_set}")
    
    print("  - Building text features...")
    text_result = build_text_features(df)
    text_df = pd.DataFrame(
        text_result.matrix.toarray(),
        columns=[name.replace("text__", "") for name in text_result.feature_names],
        index=df.index
    )
    print(f"    Text features: {len(text_df.columns)} columns")
    
    print("  - Building time features...")
    time_result = build_time_features(df)
    time_df = pd.DataFrame(
        time_result.matrix.toarray(),
        columns=[name.replace("time__", "") for name in time_result.feature_names],
        index=df.index
    )
    print(f"    Time features: {len(time_df.columns)} columns")
    
    print("  - Building stat features...")
    stat_result = build_stat_features(df)
    stat_df = pd.DataFrame(
        stat_result.matrix.toarray(),
        columns=[name.replace("stat__", "") for name in stat_result.feature_names],
        index=df.index
    )
    print(f"    Stat features: {len(stat_df.columns)} columns")
    
    print("  - Building sentiment features...")
    sentiment_result = build_sentiment_features(df)
    sentiment_df = pd.DataFrame(
        sentiment_result.matrix.toarray(),
        columns=[name.replace("sentiment__", "") for name in sentiment_result.feature_names],
        index=df.index
    )
    print(f"    Sentiment features: {len(sentiment_df.columns)} columns")
    
    features_df = pd.concat([df[["mid"]], text_df, time_df, stat_df, sentiment_df], axis=1)
    
    return features_df


def save_labels(
    labels_df: pd.DataFrame,
    clean_csv_name: str,
    label_method: str,
) -> Path:
    """Save labels to the labels directory.
    
    Args:
        labels_df: DataFrame with labels
        clean_csv_name: Name of the cleaned CSV file
        label_method: Label construction method
        
    Returns:
        Path to the saved file
    """
    root_dir = Path(__file__).resolve().parents[2]
    labels_dir = root_dir / "data" / "clean" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    basename = clean_csv_name.replace(".csv", "")
    filename = f"labels_{basename}_{label_method}.csv"
    filepath = labels_dir / filename
    
    labels_df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"Saved labels to: {filepath}")
    
    return filepath


def save_features(
    features_df: pd.DataFrame,
    clean_csv_name: str,
    feature_set: str,
) -> Path:
    """Save features to the features directory.
    
    Args:
        features_df: DataFrame with features
        clean_csv_name: Name of the cleaned CSV file
        feature_set: Feature set name
        
    Returns:
        Path to the saved file
    """
    root_dir = Path(__file__).resolve().parents[2]
    features_dir = root_dir / "data" / "clean" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    
    basename = clean_csv_name.replace(".csv", "")
    filename = f"features_{basename}_{feature_set}.csv"
    filepath = features_dir / filename
    
    features_df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"Saved features to: {filepath}")
    
    return filepath


def main():
    """Build labels and features for the dataset."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build labels and features for cleaned data")
    parser.add_argument(
        "--clean-csv",
        type=str,
        default="test_10000.csv",
        help="Name of the cleaned CSV file (default: test_10000.csv)"
    )
    parser.add_argument(
        "--label-method",
        type=str,
        default="hot_binary_v1",
        help="Label construction method (default: hot_binary_v1)"
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="base",
        help="Feature set name (default: base)"
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="Only build labels"
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="Only build features"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print(f"Building labels and features")
    print(f"Clean CSV: {args.clean_csv}")
    print(f"Label method: {args.label_method}")
    print(f"Feature set: {args.feature_set}")
    print("="*60)
    
    if not args.features_only:
        print("\n" + "="*60)
        print("Building Labels")
        print("="*60)
        labels_df, weights, threshold = build_labels_for_dataset(
            clean_csv_name=args.clean_csv,
            label_method=args.label_method,
        )
        save_labels(labels_df, args.clean_csv, args.label_method)
    
    if not args.labels_only:
        print("\n" + "="*60)
        print("Building Features")
        print("="*60)
        features_df = build_features_for_dataset(
            clean_csv_name=args.clean_csv,
            feature_set=args.feature_set,
        )
        save_features(features_df, args.clean_csv, args.feature_set)
    
    print("\n" + "="*60)
    print("Completed!")
    print("="*60)


if __name__ == "__main__":
    main()
