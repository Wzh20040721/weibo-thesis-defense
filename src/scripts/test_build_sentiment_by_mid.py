"""Test _build_sentiment_by_mid directly."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weibo_thesis.features import SentimentFeatureGroup
import pandas as pd

group = SentimentFeatureGroup()
print("Building sentiment by mid...")
mid_map = group._build_sentiment_by_mid()

print(f"Mapping size: {len(mid_map)}")

if len(mid_map) > 0:
    print("Sample mapping entries:")
    for i, (k, v) in enumerate(list(mid_map.items())[:5]):
        print(f"  {k}: {v}")
else:
    print("ERROR: Mapping is empty!")

print("\nChecking if this matches the expected path...")
expected_path = group.sentiment_dir / "中文微博情感分析结果（非日度）"
print(f"Expected path exists: {expected_path.exists()}")
print(f"Files in expected path: {len(list(expected_path.glob('*.xlsx')))}")
