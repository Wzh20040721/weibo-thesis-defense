"""Check if Excel files can be read successfully."""
from pathlib import Path
import pandas as pd

sentiment_dir = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment") / "中文微博情感分析结果（非日度）"

success_count = 0
error_count = 0
for path in sorted(sentiment_dir.glob("*.xlsx")):
    try:
        df = pd.read_excel(path, engine="openpyxl")
        if "mid" in df.columns and "情感分数" in df.columns:
            success_count += 1
            print(f"✓ {path.name}: {len(df)} rows, has sentiment scores")
        else:
            error_count += 1
            print(f"✗ {path.name}: Missing required columns")
    except Exception as e:
        error_count += 1
        print(f"✗ {path.name}: Error - {str(e)[:100]}")

print(f"\nSummary: {success_count} success, {error_count} errors")
