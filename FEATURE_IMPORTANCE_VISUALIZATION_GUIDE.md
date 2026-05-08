# 特征重要性可视化 - 完整使用指南

## 📋 已完成的工作

### 1. Topic特征简化版
**文件**: `src/weibo_thesis/features/topic_features_simplified.py`
- 只保留 `top_topic_idx` 和 `topic_entropy`
- 过滤停用词和介词（"是"、"在"、"的"等）
- 大幅减少特征数量（从17个减少到2个）

### 2. Topic One-Hot编码版
**文件**: `src/weibo_thesis/features/topic_features_onehot.py`
- 对 `top_topic_idx` 做One-Hot编码
- 便于解释哪些Topic更容易成为高热度
- 总共 n_topics + 2 个特征

### 3. 带说明的可视化脚本
**文件**: `src/scripts/generate_feature_importance_explained.py`

## 📊 将生成的4张图

| 图号 | 文件名 | 内容 | 附带说明 |
|------|--------|------|----------|
| 图1 | `feature_importance_with_tfidf_and_topic.png` | TF-IDF（聚合）+ Topic（聚合） | ✅ Topic和TF-IDF说明 |
| 图2 | `feature_importance_without_text.png` | 无TF-IDF和Topic | ✅ 基础特征说明 |
| 图3 | `feature_importance_only_tfidf.png` | 只有TF-IDF | ✅ TF-IDF说明 |
| 图4 | `feature_importance_only_topic.png` | 只有Topic | ✅ Topic详细说明 |

## 🔧 使用方法

### 方法1: 使用完整实验流程
实验会自动使用当前的完整版Topic特征（15个topic概率 + top_topic_idx + entropy）。

### 方法2: 生成4张带说明的图

```bash
cd d:/LearningResources/毕业论文
$env:PYTHONPATH="d:/LearningResources/毕业论文/src"

# 基本用法
python src/scripts/generate_feature_importance_explained.py \
    --input experiments/results/model_C_5_95_v1/20260426_210105/data/shap_summary.csv \
    --output experiments/results/model_C_5_95_v1/20260426_210105/plots \
    --model "Model C"

# 带Topic关键词
python src/scripts/generate_feature_importance_explained.py \
    --input experiments/results/model_C_5_95_v1/20260426_210105/data/shap_summary.csv \
    --output experiments/results/model_C_5_95_v1/20260426_210105/plots \
    --model "Model C" \
    --topic-words output/topic_words_summary.json
```

## 📝 生成的说明文件

每张图会附带一个同名的 `.txt` 文件，包含详细说明：

### 图1的说明示例：
```
【Topic特征说明】
───────────────────────────────────────────────

Topic（主题）特征基于LDA（Latent Dirichlet Allocation）模型对帖子内容进行主题建模。

核心特征解释：
1. topic__top_topic_idx（主导主题索引）
   - 取值范围：0 到 (n_topics-1)，如0-14
   - 含义：表示该帖子最可能属于哪个Topic
   - 注意：索引仅代表Topic编号，不具固定语义
   - 理解各Topic语义需查看其关键词

2. topic__entropy（主题分布熵）
   - 取值范围：约 0 到 log(n_topics)
   - 含义：帖子内容在各Topic上的分布均匀程度
   - 值越小（接近0）：帖子主题集中于某几个Topic
   - 值越大：帖子内容涉及多个Topic，主题分散

各Topic关键词（用于理解Topic语义）：
  Topic 0: 大模型, 技术, 应用
  Topic 1: 算力, 芯片, 企业
  ...

───────────────────────────────────────────────

如何解读Topic特征的重要性？
- SHAP值越高：该特征对模型预测影响越大
- top_topic_idx重要性高：说明该帖子属于哪个Topic对预测有重要影响
- entropy重要性高：说明帖子的主题集中/分散程度对预测有影响

【TF-IDF特征说明】
- TF-IDF词项组: 帖子文本中各词项的TF-IDF权重
  * 表示词项在当前帖子中的重要程度，相对于整个语料库
  * 权重越高说明该词项对区分帖子越有贡献
  * 已聚合成一组显示，避免图表过于拥挤
```

## 🎯 Topic特征的设计考量

### 当前方案（完整版）
```python
# 特征列表（共17个）
[
    "topic__topic0",      # Topic 0的概率
    "topic__topic1",      # Topic 1的概率
    ...,                  # 15个topic概率
    "topic__topic14",     # Topic 14的概率
    "topic__top_topic_idx",  # 主导topic索引（数值）
    "topic__entropy",     # topic分布熵
]
```

**优点**：
- 保留完整的topic概率分布信息
- 可以分析各topic概率与热度的关系

**缺点**：
- 特征数量多（17个）
- 不便于可视化

### 简化版方案
```python
# 特征列表（共2个）
[
    "topic__top_topic_idx",  # 主导topic索引（数值0-14）
    "topic__entropy",       # topic分布熵
]
```

**优点**：
- 特征数量少
- 便于可视化
- 更强的可解释性

**缺点**：
- 丢失topic概率分布信息

### One-Hot编码方案
```python
# 特征列表（共17个）
[
    "topic__is_topic0",   # 是否属于Topic 0（0或1）
    "topic__is_topic1",   # 是否属于Topic 1
    ...,                  # 15个One-Hot特征
    "topic__is_topic14",  # 是否属于Topic 14
    "topic__top_topic_idx",  # 主导topic索引（数值）
    "topic__entropy",     # topic分布熵
]
```

**优点**：
- 便于解释哪些Topic更容易成为高热度
- 特征数量适中（17个）

**缺点**：
- 比简化版特征多

## 🔄 如何切换不同方案

### 在配置文件中选择

当前配置使用完整版。如需切换，在`model_C.yaml`中添加：

```yaml
# 完整版（默认）
topic_features:
  enabled: true
  encoding: "full"  # 15个topic概率 + top_topic_idx + entropy

# 简化版（仅top_topic_idx + entropy）
topic_features:
  enabled: true
  encoding: "simplified"  # 只有top_topic_idx + entropy

# One-Hot编码版
topic_features:
  enabled: true
  encoding: "onehot"  # One-Hot(top_topic_idx) + top_topic_idx + entropy
```

## 📌 建议的使用流程

1. **先用完整版跑实验**，评估模型性能
2. **生成4张特征重要性图**，分析各特征组的贡献
3. **根据分析结果**，决定是否切换到简化版或One-Hot版
4. **在论文中**，使用说明文件来解释Topic特征的含义

## 📂 相关文件位置

- Topic特征实现：
  - 完整版：`src/weibo_thesis/features/topic_features.py`
  - 简化版：`src/weibo_thesis/features/topic_features_simplified.py`
  - One-Hot版：`src/weibo_thesis/features/topic_features_onehot.py`

- 可视化脚本：
  - 基础版：`src/scripts/generate_feature_importance_plots.py`
  - 说明版：`src/scripts/generate_feature_importance_explained.py`

- Topic关键词查看：`src/scripts/show_topic_words.py`

- LDA缓存：`experiments/cache/lda/`

## ⚠️ 注意事项

1. **LDA缓存有效**：相同数据集和参数的实验会复用缓存的LDA模型
2. **Topic说明很重要**：每次实验后都应查看附带说明，理解特征含义
3. **结合关键词分析**：只看topic_idx不够，需要结合各Topic的关键词来理解

---

**创建时间**: 2026-04-26
**相关文档**:
- `NEW_TOPIC_AND_VISUALIZATION.md` - Topic特征简化版说明
- `TFIDF_AGGREGATION_UPDATE.md` - TF-IDF聚合功能说明
- `HOW_TO_VIEW_TOPICS.md` - 如何查看Topic关键词
