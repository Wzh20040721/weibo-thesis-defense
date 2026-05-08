"""Merge basic_clean.csv with user_followers.csv on uid."""
import pandas as pd
from pathlib import Path


def merge_followers_data():
    """Merge basic_clean.csv with user_followers.csv on uid (right join)."""
    base_dir = Path("d:/LearningResources/毕业论文/data")
    
    # Load basic_clean.csv
    basic_clean_path = base_dir / "clean" / "basic_clean.csv"
    print(f"Loading basic_clean.csv from {basic_clean_path}")
    df_basic = pd.read_csv(basic_clean_path, encoding='utf-8-sig')
    print(f"  - Loaded {len(df_basic)} rows")
    
    # Check for NaN in uid column
    nan_count = df_basic['uid'].isna().sum()
    print(f"  - NaN values in uid: {nan_count}")
    
    # Remove rows with NaN uid if any
    if nan_count > 0:
        print(f"  - Removing {nan_count} rows with NaN uid")
        df_basic = df_basic.dropna(subset=['uid'])
        print(f"  - Remaining rows: {len(df_basic)}")
    
    # Load user_followers.csv
    followers_path = base_dir / "user_followers.csv"
    print(f"\nLoading user_followers.csv from {followers_path}")
    df_followers = pd.read_csv(followers_path, encoding='utf-8-sig')
    print(f"  - Loaded {len(df_followers)} rows")
    
    # Check uid values
    print(f"\nUID analysis:")
    print(f"  - basic_clean unique uids: {df_basic['uid'].nunique()}")
    print(f"  - user_followers unique uids: {df_followers['uid'].nunique()}")
    
    # Convert uid to same type (int64) for both dataframes
    df_basic['uid'] = df_basic['uid'].astype('int64')
    df_followers['uid'] = df_followers['uid'].astype('int64')
    
    # Find common uids
    common_uids = set(df_basic['uid']).intersection(set(df_followers['uid']))
    print(f"  - Common uids: {len(common_uids)}")
    
    # Perform right join (keep all rows from user_followers)
    print(f"\nPerforming right join on uid...")
    df_merged = pd.merge(
        df_basic,
        df_followers,
        on='uid',
        how='right',
        suffixes=('', '_follower')
    )
    
    print(f"  - Merged dataset has {len(df_merged)} rows")
    print(f"  - Merged dataset has {len(df_merged.columns)} columns")
    
    # Check matching results
    matched = df_merged['mid'].notna().sum()
    unmatched = df_merged['mid'].isna().sum()
    print(f"\nMatching statistics:")
    print(f"  - Matched rows (have basic_clean data): {matched}")
    print(f"  - Unmatched rows (no basic_clean data): {unmatched}")
    print(f"  - Match rate: {matched/len(df_merged)*100:.1f}%")
    
    # Show sample of matched rows
    if matched > 0:
        print(f"\nSample of MATCHED rows:")
        matched_sample = df_merged[df_merged['mid'].notna()].head(3)
        print(matched_sample[['uid', 'mid', 'followers_count', 'screen_name', 'comment_num', 'star_num', 'retweet_num']].to_string())
    
    # Show sample of unmatched rows
    if unmatched > 0:
        print(f"\nSample of UNMATCHED rows:")
        unmatched_sample = df_merged[df_merged['mid'].isna()].head(3)
        print(unmatched_sample[['uid', 'followers_count', 'screen_name']].to_string())
    
    # Save merged data
    output_path = base_dir / "clean" / "basic_clean_with_followers.csv"
    df_merged.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n✓ Saved merged data to: {output_path}")
    print(f"  - File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # Show column summary
    print(f"\nMerged columns ({len(df_merged.columns)} total):")
    basic_cols = [c for c in df_basic.columns if c not in df_merged.columns or c == 'uid']
    follower_cols = [c for c in df_followers.columns]
    print(f"  - From basic_clean: {basic_cols}")
    print(f"  - From user_followers: {follower_cols}")
    
    return df_merged


if __name__ == "__main__":
    merge_followers_data()
