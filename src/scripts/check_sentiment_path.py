"""Check sentiment_dir path."""
from pathlib import Path

print("Expected path based on DEFAULT_SENTIMENT_DIR:")
default_path = Path(__file__).resolve().parents[1] / "weibo_thesis" / "data" / "cleaned" / "sentiment"
print(f"  {default_path}")
print(f"  Exists: {default_path.exists()}")

print("\nActual path where data is:")
actual_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment")
print(f"  {actual_path}")
print(f"  Exists: {actual_path.exists()}")
print(f"  Excel files: {len(list(actual_path.glob('中文微博情感分析结果（非日度）/*.xlsx')))}")
