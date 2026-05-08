"""Test script for hot_binary_followers label construction method."""
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from weibo_thesis.labeling.build_labels import (
    build_labels_by_followers,
    construct_labels,
    LABEL_METHODS,
)


def create_test_data():
    """Create test data with follower counts."""
    np.random.seed(42)
    n_samples = 1000
    
    # Create follower distribution
    follower_counts = np.concatenate([
        np.random.randint(1, 1000, 300),      # Group 0
        np.random.randint(1000, 10000, 300),   # Group 1
        np.random.randint(10000, 100000, 200), # Group 2
        np.random.randint(100000, 1000000, 150), # Group 3
        np.random.randint(1000000, 10000000, 50), # Group 4
    ])
    np.random.shuffle(follower_counts)
    
    # Create engagement metrics
    comment_num = np.random.randint(0, 1000, n_samples)
    star_num = np.random.randint(0, 5000, n_samples)
    retweet_num = np.random.randint(0, 2000, n_samples)
    
    # Add some correlation with followers for more realistic data
    engagement_multiplier = 1 + (follower_counts / 100000)
    comment_num = (comment_num * engagement_multiplier).astype(int)
    star_num = (star_num * engagement_multiplier).astype(int)
    retweet_num = (retweet_num * engagement_multiplier).astype(int)
    
    df = pd.DataFrame({
        'mid': range(n_samples),
        'uid': range(n_samples),
        'comment_num': comment_num,
        'star_num': star_num,
        'retweet_num': retweet_num,
        'followers_count': follower_counts,
    })
    
    return df


def test_build_labels_by_followers():
    """Test build_labels_by_followers function."""
    print("=" * 60)
    print("Testing build_labels_by_followers()")
    print("=" * 60)
    
    # Create test data
    df = create_test_data()
    print(f"\nCreated test data with {len(df)} samples")
    print(f"Follower count distribution:")
    print(f"  - Min: {df['followers_count'].min():,}")
    print(f"  - Max: {df['followers_count'].max():,}")
    print(f"  - Mean: {df['followers_count'].mean():,.0f}")
    
    # Test with default parameters
    group_boundaries = [1000, 10000, 100000, 1000000]
    
    print(f"\nTesting with group_boundaries: {group_boundaries}")
    labeled, weights, threshold = build_labels_by_followers(
        df,
        selection_quantile=0.8,
        label_quantile=0.8,
        group_boundaries=group_boundaries,
    )
    
    print(f"\nResults:")
    print(f"  - Number of groups: {len(group_boundaries) + 1}")
    print(f"  - Average threshold: {threshold:.6f}")
    print(f"  - Hot samples: {labeled['is_hot'].sum()} ({labeled['is_hot'].mean()*100:.1f}%)")
    
    print(f"\nGroup distribution:")
    for group_id in sorted(labeled['follower_group'].unique()):
        group_df = labeled[labeled['follower_group'] == group_id]
        hot_count = group_df['is_hot'].sum()
        print(f"  - Group {group_id}: {len(group_df)} samples, {hot_count} hot ({hot_count/len(group_df)*100:.1f}%)")
    
    print(f"\nGroup-specific thresholds:")
    for group_id, group_threshold in labeled.attrs.get('group_thresholds', {}).items():
        print(f"  - Group {group_id}: {group_threshold:.6f}")
    
    print("\n✓ build_labels_by_followers() test passed!")
    return labeled, weights, threshold


def test_construct_labels():
    """Test construct_labels with hot_binary_followers method."""
    print("\n" + "=" * 60)
    print("Testing construct_labels() with hot_binary_followers")
    print("=" * 60)
    
    # Create test data
    df = create_test_data()
    
    # Test via construct_labels
    labeled, weights, threshold = construct_labels(
        df,
        method="hot_binary_followers",
        selection_quantile=0.8,
        label_quantile=0.8,
        group_boundaries=[1000, 10000, 100000, 1000000],
    )
    
    print(f"\nResults via construct_labels:")
    print(f"  - Hot samples: {labeled['is_hot'].sum()} ({labeled['is_hot'].mean()*100:.1f}%)")
    print(f"  - Threshold: {threshold:.6f}")
    
    print("\n✓ construct_labels() test passed!")
    return labeled, weights, threshold


def test_custom_boundaries():
    """Test with custom group boundaries."""
    print("\n" + "=" * 60)
    print("Testing with custom group boundaries")
    print("=" * 60)
    
    # Create test data
    df = create_test_data()
    
    # Test with 3 groups
    print("\nTest 1: 3 groups [500, 5000]")
    labeled, weights, threshold = build_labels_by_followers(
        df,
        selection_quantile=0.8,
        label_quantile=0.8,
        group_boundaries=[500, 5000],
    )
    print(f"  - Hot samples: {labeled['is_hot'].sum()} ({labeled['is_hot'].mean()*100:.1f}%)")
    
    # Test with 2 groups
    print("\nTest 2: 2 groups [5000]")
    labeled, weights, threshold = build_labels_by_followers(
        df,
        selection_quantile=0.8,
        label_quantile=0.8,
        group_boundaries=[5000],
    )
    print(f"  - Hot samples: {labeled['is_hot'].sum()} ({labeled['is_hot'].mean()*100:.1f}%)")
    
    print("\n✓ Custom boundaries test passed!")


def show_available_methods():
    """Show all available label construction methods."""
    print("\n" + "=" * 60)
    print("Available label construction methods:")
    print("=" * 60)
    for name, info in LABEL_METHODS.items():
        print(f"\n  - {name}")
        print(f"    Description: {info['description']}")
        print(f"    Default params: {info['params']}")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Testing hot_binary_followers Label Construction Method")
    print("=" * 60)
    
    try:
        # Run tests
        test_build_labels_by_followers()
        test_construct_labels()
        test_custom_boundaries()
        show_available_methods()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
