import pandas as pd

# 读取CSV文件
posts_df = pd.read_csv('d:/LearningResources/毕业论文/data/clean/yellow_v_posts.csv')
followers_df = pd.read_csv('d:/LearningResources/毕业论文/data/user_followers.csv')

print(f"原始帖子数量: {len(posts_df)}")
print(f"用户数量: {len(followers_df)}")

# 只从右表取 followers_count 列
followers_subset = followers_df[['uid', 'followers_count']]

# left join
merged_df = posts_df.merge(followers_subset, on='uid', how='left')

print(f"合并后帖子数量: {len(merged_df)}")

# 删除互动为0的帖子（retweet_num、comment_num、star_num 都为0）
nonzero_df = merged_df[
    (merged_df['retweet_num'] != 0) | 
    (merged_df['comment_num'] != 0) | 
    (merged_df['star_num'] != 0)
]

print(f"删除零互动后帖子数量: {len(nonzero_df)}")
print(f"删除了 {len(merged_df) - len(nonzero_df)} 条零互动帖子")

# 保存结果
output_path = 'd:/LearningResources/毕业论文/data/clean/yellow_v_posts_nonzero.csv'
nonzero_df.to_csv(output_path, index=False)

print(f"结果已保存到: {output_path}")
