"""Test sentiment feature building directly."""
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weibo_thesis.features import build_sentiment_features

data_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\weibo_ai_cleaned.csv")
df = pd.read_csv(data_path, nrows=100)

print("Testing sentiment feature building...")
print(f"df['mid'] dtype: {df['mid'].dtype}")
print(f"df['mid'] sample: {df['mid'].head().tolist()}")

result = build_sentiment_features(df)
sentiment_df = pd.DataFrame(
    result.matrix.toarray(),
    columns=result.feature_names,
    index=df.index
)

print("\nSentiment features:")
print(sentiment_df.head(10))

print("\nSentiment feature statistics:")
print(sentiment_df.describe())

print("\nChecking if sentiment data is loaded:")
print(f"sentiment__sentiment_score unique values: {sentiment_df['sentiment__sentiment_score'].nunique()}")
print(f"sentiment__sentiment_score sample: {sentiment_df['sentiment__sentiment_score'].head(20).tolist()}")
