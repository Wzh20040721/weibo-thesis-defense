"""Debug script to check sentiment data structure."""
import pandas as pd
from pathlib import Path

sentiment_dir = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment")

excel_files = list((sentiment_dir / "中文微博情感分析结果（非日度）").glob("*.xlsx"))
print(f"Found {len(excel_files)} Excel files")

if excel_files:
    test_file = excel_files[0]
    print(f"\nReading: {test_file.name}")
    df = pd.read_excel(test_file, engine="openpyxl")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    
    if "mid" in df.columns:
        print(f"\nmid column dtype: {df['mid'].dtype}")
        print(f"Sample mids: {df['mid'].head(10).tolist()}")
