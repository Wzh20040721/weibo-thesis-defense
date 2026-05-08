"""Full debug of sentiment feature building process."""
import pandas as pd
from pathlib import Path

sentiment_dir = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment") / "中文微博情感分析结果（非日度）"

print("Step 1: Building mid to sentiment mapping from ALL Excel files...")
mapping = {}
file_count = 0
for path in sorted(sentiment_dir.glob("*.xlsx")):
    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        print(f"  Error reading {path.name}: {e}")
        continue
    
    if "mid" in df.columns and "情感分数" in df.columns:
        mids = pd.to_numeric(df["mid"], errors="coerce").round().astype("Int64")
        scores = pd.to_numeric(df["情感分数"], errors="coerce")
        
        for mid_val, score_val in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
            if pd.isna(mid_val) or pd.isna(score_val):
                continue
            mapping[int(mid_val)] = float(score_val)
        
        file_count += 1

print(f"  Processed {file_count} Excel files")
print(f"  Total mapping entries: {len(mapping)}")

if len(mapping) == 0:
    print("\nERROR: No sentiment data was loaded!")
    exit(1)

print("\nStep 2: Loading data...")
data_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\weibo_ai_cleaned.csv")
df = pd.read_csv(data_path, nrows=100)
print(f"  Loaded {len(df)} records")

print("\nStep 3: Building sentiment features...")
mids = df.get("mid", pd.Series([pd.NA] * len(df), index=df.index))
numeric_mids = pd.to_numeric(mids, errors="coerce").round().astype("Int64")
sentiment_score = numeric_mids.map(mapping).astype(float)

print(f"  sentiment_score sample: {sentiment_score.head(10).tolist()}")
print(f"  sentiment_score notna count: {sentiment_score.notna().sum()}")
print(f"  sentiment_score mean: {sentiment_score.mean()}")

if sentiment_score.notna().sum() > 0:
    print(f"\nSUCCESS: Found {sentiment_score.notna().sum()} sentiment scores!")
    print(f"Non-zero sentiment scores: {(sentiment_score > 0).sum()}")
    print(f"Non-zero sample values: {sentiment_score[sentiment_score > 0].head(10).tolist()}")
else:
    print("\nERROR: No sentiment scores were mapped!")
    print(f"Checking if mids are in mapping...")
    for i in range(min(5, len(df))):
        mid_val = int(df["mid"].iloc[i])
        if mid_val in mapping:
            print(f"  mid {mid_val}: FOUND -> {mapping[mid_val]}")
        else:
            print(f"  mid {mid_val}: NOT FOUND")
