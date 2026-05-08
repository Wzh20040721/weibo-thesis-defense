"""Verify the generated labels and features."""
import pandas as pd
from pathlib import Path

data_dir = Path(r"D:\LearningResources\毕业论文\data\clean")

# Check labels
labels_file = data_dir / "labels" / "labels_test_10000_hot_binary_v1.csv"
if labels_file.exists():
    labels_df = pd.read_csv(labels_file)
    print(f"Labels file exists: {labels_file}")
    print(f"  Shape: {labels_df.shape}")
    print(f"  Columns: {labels_df.columns.tolist()}")
    print(f"  Hot samples: {labels_df['is_hot'].sum()} ({labels_df['is_hot'].mean()*100:.1f}%)")
    print(f"  Sample:\n{labels_df.head()}")
else:
    print(f"Labels file not found: {labels_file}")

# Check features
features_file = data_dir / "features" / "features_test_10000_base.csv"
if features_file.exists():
    features_df = pd.read_csv(features_file)
    print(f"\nFeatures file exists: {features_file}")
    print(f"  Shape: {features_df.shape}")
    print(f"  Columns: {features_df.columns.tolist()}")
    print(f"  Sample:\n{features_df.head()}")
else:
    print(f"Features file not found: {features_file}")

# Check test data
test_file = data_dir / "test_10000.csv"
if test_file.exists():
    test_df = pd.read_csv(test_file)
    print(f"\nTest data file exists: {test_file}")
    print(f"  Shape: {test_df.shape}")
    print(f"  Columns: {test_df.columns.tolist()}")
else:
    print(f"Test data file not found: {test_file}")
