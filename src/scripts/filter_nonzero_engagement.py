"""Filter posts with non-zero total engagement."""
import pandas as pd
from pathlib import Path

input_path = Path(r"D:\LearningResources\毕业论文\data\clean\test_10000.csv")
output_path = Path(r"D:\LearningResources\毕业论文\data\clean\test_10000_nonzero_engagement.csv")

print(f"Loading data from: {input_path}")
df = pd.read_csv(input_path)
print(f"Original records: {len(df)}")

# Calculate total engagement
df['total_engagement'] = df['comment_num'] + df['star_num'] + df['retweet_num']

# Filter non-zero engagement
df_filtered = df[df['total_engagement'] > 0].copy()
df_filtered = df_filtered.drop(columns=['total_engagement'])

print(f"Filtered records (engagement > 0): {len(df_filtered)}")
print(f"Removed records: {len(df) - len(df_filtered)}")

# Save
df_filtered.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"\nSaved to: {output_path}")
