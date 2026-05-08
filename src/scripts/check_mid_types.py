"""Debug script to check mid matching between datasets."""
import pandas as pd
from pathlib import Path

data_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\weibo_ai_cleaned.csv")
df = pd.read_csv(data_path)

print(f"Total records: {len(df)}")
print(f"mid column dtype: {df['mid'].dtype}")
print(f"Sample mids: {df['mid'].head(10).tolist()}")

sentiment_dir = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment")
excel_files = list((sentiment_dir / "中文微博情感分析结果（非日度）").glob("*.xlsx"))

all_sentiment_mids = set()
for f in excel_files:
    temp_df = pd.read_excel(f, engine="openpyxl", usecols=["mid"])
    all_sentiment_mids.update(temp_df["mid"].dropna().astype(int).tolist())

print(f"\nTotal sentiment mids: {len(all_sentiment_mids)}")
print(f"Sample sentiment mids: {list(all_sentiment_mids)[:10]}")

data_mids = set(df["mid"].dropna().astype(int).tolist())
print(f"\nTotal data mids: {len(data_mids)}")

matching_mids = data_mids.intersection(all_sentiment_mids)
print(f"Matching mids: {len(matching_mids)}")
print(f"Match rate: {len(matching_mids) / len(data_mids) * 100:.2f}%")
