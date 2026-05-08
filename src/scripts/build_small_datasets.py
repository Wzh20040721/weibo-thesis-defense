import pandas as pd

# 读取原始数据
df = pd.read_csv("d:/LearningResources/毕业论文/data/cleaned/weibo_ai_cleaned.csv")

# 随机抽取100条（假设数据量够大，基本都能匹配到情感分数）
test_df = df.sample(n=10000, random_state=42)

# 保存为测试文件
test_df.to_csv("d:/LearningResources/毕业论文/data/cleaned/test_100.csv", index=False)

# 然后修改配置文件指定这个数据源