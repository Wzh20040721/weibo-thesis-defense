"""Debug sentiment by mid building."""
import pandas as pd
from pathlib import Path

sentiment_dir = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment") / "中文微博情感分析结果（非日度）"

mapping = {}
for path in sorted(sentiment_dir.glob("*.xlsx"))[:1]:
    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        print(f"Error reading {path}: {e}")
        continue
    
    if "mid" in df.columns and "情感分数" in df.columns:
        mids = pd.to_numeric(df["mid"], errors="coerce").round().astype("Int64")
        scores = pd.to_numeric(df["情感分数"], errors="coerce")
        
        print(f"Processing: {path.name}")
        print(f"Total rows: {len(df)}")
        print(f"Valid mids: {mids.notna().sum()}")
        print(f"Valid scores: {scores.notna().sum()}")
        print(f"\nSample mid-score pairs:")
        for i in range(min(10, len(df))):
            print(f"  mid={mids.iloc[i]}, score={scores.iloc[i]}")
        
        for mid_val, score_val in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
            if pd.isna(mid_val) or pd.isna(score_val):
                continue
            mapping[int(mid_val)] = float(score_val)
        
        print(f"\nMapping size: {len(mapping)}")
        print(f"Sample mapping entries:")
        for i, (k, v) in enumerate(list(mapping.items())[:5]):
            print(f"  {k}: {v}")
        
        break

print("\n" + "="*50)
print("Testing with actual data...")

data_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\weibo_ai_cleaned.csv")
df = pd.read_csv(data_path, nrows=10)

print(f"\nData mids (as float): {df['mid'].tolist()}")
print(f"Data mids (as int): {[int(x) for x in df['mid'].tolist() if pd.notna(x)]}")

test_mids = [int(x) for x in df['mid'].tolist() if pd.notna(x)]
print(f"\nMapping lookup for test mids:")
for mid in test_mids[:5]:
    if mid in mapping:
        print(f"  {mid}: FOUND -> {mapping[mid]}")
    else:
        print(f"  {mid}: NOT FOUND")
