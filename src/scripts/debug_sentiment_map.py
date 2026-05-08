"""Debug pandas map function with Int64."""
import pandas as pd
from pathlib import Path

sentiment_dir = Path(r"D:\LearningResources\毕业论文\data\cleaned\sentiment") / "中文微博情感分析结果（非日度）"

mapping = {}
for path in sorted(sentiment_dir.glob("*.xlsx"))[:1]:
    df = pd.read_excel(path, engine="openpyxl")
    if "mid" in df.columns and "情感分数" in df.columns:
        mids = pd.to_numeric(df["mid"], errors="coerce").round().astype("Int64")
        scores = pd.to_numeric(df["情感分数"], errors="coerce")
        
        for mid_val, score_val in zip(mids.to_numpy(), scores.to_numpy(), strict=False):
            if pd.isna(mid_val) or pd.isna(score_val):
                continue
            mapping[int(mid_val)] = float(score_val)

print(f"Mapping type: {type(mapping)}")
print(f"Mapping keys type: {type(list(mapping.keys())[0])}")
print(f"Mapping sample: {list(mapping.items())[:3]}")

data_path = Path(r"D:\LearningResources\毕业论文\data\cleaned\weibo_ai_cleaned.csv")
df = pd.read_csv(data_path, nrows=10)

numeric_mids = pd.to_numeric(df["mid"], errors="coerce").round().astype("Int64")

print(f"\nnumeric_mids dtype: {numeric_mids.dtype}")
print(f"numeric_mids values: {numeric_mids.tolist()}")

result = numeric_mids.map(mapping)
print(f"\nMap result: {result.tolist()}")
print(f"Map result dtype: {result.dtype}")

result2 = numeric_mids.map(lambda x: mapping.get(int(x), float('nan')))
print(f"\nMap with lambda result: {result2.tolist()}")
print(f"Map with lambda result dtype: {result2.dtype}")
