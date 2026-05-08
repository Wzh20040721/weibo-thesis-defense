import pandas as pd

# 读取两个CSV文件
df_basic = pd.read_csv(r'd:\LearningResources\毕业论文\data\clean\basic_clean.csv')
df_followers = pd.read_csv(r'd:\LearningResources\毕业论文\data\clean\basic_clean_with_followers.csv')

print(f"基础文件行数: {len(df_basic)}")
print(f"包含粉丝数据的文件行数: {len(df_followers)}")

# 使用'mid'字段作为唯一标识符，从基础文件中删除第二个文件中存在的行
mids_to_remove = set(df_followers['mid'].astype(str))
df_filtered = df_basic[~df_basic['mid'].astype(str).isin(mids_to_remove)]

print(f"删除后的行数: {len(df_filtered)}")
print(f"删除了 {len(df_basic) - len(df_filtered)} 行")

# 保存结果到新文件
output_path = r'd:\LearningResources\毕业论文\data\clean\basic_clean_without_followers.csv'
df_filtered.to_csv(output_path, index=False, encoding='utf-8')
print(f"结果已保存到: {output_path}")
