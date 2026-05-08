"""Verify the generated dataset."""
import pandas as pd
from pathlib import Path

output_dir = Path(r"D:\LearningResources\毕业论文\data\describe")
dataset_file = output_dir / "full_dataset_with_features_and_labels.csv"

print("Loading generated dataset...")
df = pd.read_csv(dataset_file)

print(f"\nDataset shape: {df.shape}")
print(f"Total columns: {len(df.columns)}")

print("\nFirst 10 columns:")
print(df.columns[:10].tolist())

print("\nLast 10 columns (features and labels):")
print(df.columns[-10:].tolist())

print("\nChecking sentiment features:")
sentiment_cols = [col for col in df.columns if 'sentiment' in col]
print(f"  Sentiment columns: {sentiment_cols}")
for col in sentiment_cols:
    print(f"\n  {col}:")
    print(f"    Mean: {df[col].mean():.4f}")
    print(f"    Std: {df[col].std():.4f}")
    print(f"    Min: {df[col].min():.4f}")
    print(f"    Max: {df[col].max():.4f}")
    print(f"    Non-zero count: {(df[col] != 0).sum()}")
    print(f"    Sample: {df[col].head(10).tolist()}")

print("\nChecking label features:")
label_cols = ['heat_score', 'is_hot']
for col in label_cols:
    if col in df.columns:
        print(f"\n  {col}:")
        print(f"    Mean: {df[col].mean():.4f}")
        print(f"    Std: {df[col].std():.4f}")
        print(f"    Unique values: {df[col].nunique()}")

print("\nFirst 5 rows of key features:")
key_cols = sentiment_cols + ['heat_score', 'is_hot']
key_cols = [col for col in key_cols if col in df.columns]
print(df[key_cols].head())
