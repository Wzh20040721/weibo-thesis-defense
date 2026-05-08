"""Verify the final data directory structure."""
from pathlib import Path

data_dir = Path(r"D:\LearningResources\毕业论文\data")

print("="*60)
print("Final Data Directory Structure")
print("="*60)

def print_tree(path: Path, prefix: str = "", max_depth: int = 3, current_depth: int = 0):
    """Print directory tree."""
    if current_depth >= max_depth:
        return
    
    try:
        items = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name))
        for i, item in enumerate(items):
            is_last = i == len(items) - 1
            current_prefix = prefix + ("└── " if is_last else "├── ")
            print(f"{current_prefix}{item.name}")
            
            if item.is_dir():
                next_prefix = prefix + ("    " if is_last else "│   ")
                print_tree(item, next_prefix, max_depth, current_depth + 1)
    except PermissionError:
        pass

print_tree(data_dir)

print("\n" + "="*60)
print("Key Files")
print("="*60)

# Check key files
key_files = {
    "Basic Clean Data": data_dir / "clean" / "basic_clean.csv",
    "Test Data": data_dir / "clean" / "test_10000.csv",
    "Labels (basic_clean)": data_dir / "clean" / "labels" / "labels_basic_clean_hot_binary_v1.csv",
    "Features (basic_clean)": data_dir / "clean" / "features" / "features_basic_clean_base.csv",
    "Labels (test)": data_dir / "clean" / "labels" / "labels_test_10000_hot_binary_v1.csv",
    "Features (test)": data_dir / "clean" / "features" / "features_test_10000_base.csv",
}

for name, path in key_files.items():
    status = "✓" if path.exists() else "✗"
    print(f"{status} {name}: {path.exists()}")

print("\n" + "="*60)
print("Raw Data Counts")
print("="*60)

raw_origin = data_dir / "raw" / "basic_origin_data"
if raw_origin.exists():
    csv_count = len(list(raw_origin.glob("*.csv")))
    print(f"Raw Weibo CSV files: {csv_count}")

raw_sentiment = data_dir / "raw" / "sentiment"
if raw_sentiment.exists():
    nondaily = raw_sentiment / "中文微博情感分析结果（非日度）"
    daily = raw_sentiment / "中文微博日度情感分析结果"
    
    if nondaily.exists():
        xlsx_count = len(list(nondaily.glob("*.xlsx")))
        print(f"Non-daily Sentiment Excel files: {xlsx_count}")
    
    if daily.exists():
        csv_count = len(list(daily.glob("*.csv")))
        print(f"Daily Sentiment CSV files: {csv_count}")

print("\n" + "="*60)
print("Clean Data Counts")
print("="*60)

clean_labels = data_dir / "clean" / "labels"
if clean_labels.exists():
    label_count = len(list(clean_labels.glob("*.csv")))
    print(f"Label files: {label_count}")

clean_features = data_dir / "clean" / "features"
if clean_features.exists():
    feature_count = len(list(clean_features.glob("*.csv")))
    print(f"Feature files: {feature_count}")

print("\nCompleted!")
