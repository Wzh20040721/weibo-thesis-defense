"""Move raw data to new directory structure."""
import shutil
from pathlib import Path

base_dir = Path(r"D:\LearningResources\毕业论文\data")

# Move raw weibo files
raw_source = base_dir / "raw"
raw_origin_dest = base_dir / "raw" / "basic_origin_data"

if raw_source.exists():
    for f in raw_source.glob("weibo_posts_*.csv"):
        dest = raw_origin_dest / f.name
        print(f"Moving {f.name} to {raw_origin_dest}")
        shutil.copy(f, dest)

# Move sentiment files
sentiment_source = base_dir / "cleaned" / "sentiment"
sentiment_dest = base_dir / "raw" / "sentiment"

if sentiment_source.exists():
    # Move nondaily sentiment files
    nondaily_source = sentiment_source / "中文微博情感分析结果（非日度）"
    nondaily_dest = sentiment_dest / "中文微博情感分析结果（非日度）"
    if nondaily_source.exists():
        for f in nondaily_source.glob("*.xlsx"):
            dest = nondaily_dest / f.name
            print(f"Moving {f.name} to {nondaily_dest}")
            shutil.copy(f, dest)
    
    # Move daily sentiment files
    daily_source = sentiment_source / "中文微博日度情感分析结果"
    daily_dest = sentiment_dest / "中文微博日度情感分析结果"
    if daily_source.exists():
        for f in daily_source.glob("*.csv"):
            dest = daily_dest / f.name
            print(f"Moving {f.name} to {daily_dest}")
            shutil.copy(f, dest)

print("\nDone!")
