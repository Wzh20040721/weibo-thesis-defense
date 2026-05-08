"""Check if sentiment feature caching is causing issues."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weibo_thesis.features import SentimentFeatureGroup
import pandas as pd

data_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\weibo_ai_cleaned.csv")
df = pd.read_csv(data_path, nrows=100)

print("Testing with cache_root specified...")
group = SentimentFeatureGroup(cache_root=Path(r"D:\LearningResources\毕业论文\src\scripts\test_cache"))
result = group.build(df)
sentiment_df = pd.DataFrame(
    result.matrix.toarray(),
    columns=result.feature_names,
    index=df.index
)

print("\nSentiment features:")
print(sentiment_df.head(10))
print(f"\nMean sentiment score: {sentiment_df['sentiment__sentiment_score'].mean()}")

print("\nChecking cache files...")
cache_dir = Path(r"D:\LearningResources\毕业论文\src\scripts\test_cache")
if cache_dir.exists():
    for f in cache_dir.glob("**/*"):
        print(f"  {f}")
