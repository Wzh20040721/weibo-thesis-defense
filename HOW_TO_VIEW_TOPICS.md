# 如何查看Topic关键词

## 方法1：运行专用脚本（推荐）

运行以下命令查看所有Topic的关键词：

```bash
cd d:/LearningResources/毕业论文
$env:PYTHONPATH="d:/LearningResources/毕业论文/src"
python src/scripts/show_topic_words.py
```

**输出示例：**
```
================================================================================
LDA Topic 关键词查看工具
================================================================================

正在加载数据...
数据加载完成: 434988 条微博

正在训练LDA模型（可能需要几分钟）...

================================================================================
LDA Topic 分析结果（共 15 个topic）
================================================================================

Topic  0 
  关键词: 大模型, 技术, 应用, 企业, 发展, 数据, 行业, AI, 智能, 创新

Topic  1 
  关键词: 算力, 芯片, 技术, 企业, 发展, 投资, 产业, 数据, 行业, 市场

Topic  2 [已排除 - AI相关]
  关键词: 人工智能, AI, 机器学习, 深度学习, 算法, ...

...（省略其他Topic）

================================================================================
Topic摘要已保存到: output/topic_words_summary.csv
================================================================================
```

**生成的CSV文件包含：**
- `topic_id`: Topic编号
- `is_excluded`: 是否被排除（AI相关主题会被排除）
- `top_words`: Top 10关键词
- `all_words`: Top 10关键词（完整格式）

## 方法2：在实验代码中查看

在训练LDA模型后，topic words会保存在metadata中：

```python
from weibo_thesis.features.topic_features import TopicFeatureGroup

# 构建Topic特征
topic_group = TopicFeatureGroup(n_topics=15)
result = topic_group.build(df, fit=True)

# 获取topic words
topic_words = result.metadata["topic_words"]

# 打印每个topic的关键词
for i, words in enumerate(topic_words):
    print(f"Topic {i}: {', '.join(words[:10])}")
```

## 方法3：从实验结果中提取

在实验的输出结果中，Topic信息会保存在实验输出目录。

## 理解Topic标签

在特征名称中，Topic会显示为：
- `topic__topic0_大模型_技术_应用` - 表示Topic 0的标签是大模型、技术、应用
- `[已排除]` - 表示该Topic被判定为AI相关主题，已从特征中移除

## 如何解读Topic

1. **查看Top词**：每个Topic显示最重要的10个词
2. **识别主题**：根据关键词判断该Topic代表什么主题
3. **理解分布**：某些文档可能同时属于多个Topic

## 常见Topic类型

根据代码中的AI_TOPIC_EXCLUDE_TERMS，以下词相关的Topic会被排除：
- 人工智能相关：人工智能, AI, 大模型, 机器人, 算法
- 技术相关：chatgpt, gpt, deepseek, llm, aigc
- 其他AI术语：多模态, 智能体, 机器学习, 算力, 生成式

## 在论文中使用

在论文中，你可以：
1. 列出每个Topic的关键词
2. 根据关键词命名每个Topic（如"技术发展"、"产业投资"等）
3. 分析每个Topic在高低热度帖子中的分布差异
4. 在SHAP可视化中引用Topic名称

## 示例：在论文中展示Topic

```markdown
### Topic分析结果

我们对微博内容进行LDA主题建模，发现以下主要Topic：

| Topic ID | 主题名称 | Top关键词 |
|----------|----------|----------|
| Topic 0 | 技术应用 | 大模型, 技术, 应用, 企业 |
| Topic 1 | 产业发展 | 算力, 芯片, 投资, 市场 |
| Topic 2 | [已排除] | 人工智能, AI, ... |
| ... | ... | ... |

```
