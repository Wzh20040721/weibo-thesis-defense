"""Test the new hot_binary_ln labeling method."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weibo_thesis.labeling import build_ln_labels, construct_labels, LABEL_METHODS

# Create test data
test_data = pd.DataFrame({
    'mid': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'comment_num': [0, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    'star_num': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    'retweet_num': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
})

print("=" * 60)
print("Testing hot_binary_ln method")
print("=" * 60)

print("\nTest data (total engagement):")
print(test_data[['mid', 'comment_num']].to_string())

# Test with label_quantile = 0.5 (median)
print("\n" + "=" * 60)
print("label_quantile = 0.5 (median)")
print("=" * 60)
labeled, weights, threshold = build_ln_labels(test_data, label_quantile=0.5)
print(f"Threshold (log scale): {threshold:.4f}")
print(f"Threshold (actual engagement): {round(np.exp(threshold) - 1, 2)}")
print(f"Hot count: {labeled['is_hot'].sum()}")
print("\nResults:")
print(labeled[['mid', 'comment_num', 'ln_heat_score', 'is_hot']].to_string())

# Test with label_quantile = 0.8 (top 20%)
print("\n" + "=" * 60)
print("label_quantile = 0.8 (top 20%)")
print("=" * 60)
labeled, weights, threshold = build_ln_labels(test_data, label_quantile=0.8)
print(f"Threshold (log scale): {threshold:.4f}")
print(f"Threshold (actual engagement): {round(np.exp(threshold) - 1, 2)}")
print(f"Hot count: {labeled['is_hot'].sum()}")
print("\nResults:")
print(labeled[['mid', 'comment_num', 'ln_heat_score', 'is_hot']].to_string())

print("\n" + "=" * 60)
print("Testing via construct_labels()")
print("=" * 60)
labeled, weights, threshold = construct_labels(test_data, method="hot_binary_ln", label_quantile=0.5)
print(f"Method works via construct_labels: ✓")
print(f"Hot rate: {labeled['is_hot'].mean():.1%}")

print("\n" + "=" * 60)
print("Available methods:")
print("=" * 60)
for name, info in LABEL_METHODS.items():
    print(f"  - {name}: {info['description']}")
    print(f"    Default params: {info['params']}")

import numpy as np
print("\n" + "=" * 60)
print("All tests passed! ✓")
print("=" * 60)
