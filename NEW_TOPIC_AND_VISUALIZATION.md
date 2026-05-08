# Topic特征简化版和4张特征重要性图

## 📋 本次更新的内容

### 1. Topic特征简化版
**文件**: `src/weibo_thesis/features/topic_features_simplified.py`

#### 主要改进：
- ✅ **大幅减少特征数量**：从17个特征减少到2个特征
  - 原来：15个topic概率 + `top_topic_idx` + `topic_entropy` = 17个
  - 现在：只保留 `top_topic_idx` + `topic_entropy` = 2个
- ✅ **过滤停用词和介词**：自动过滤"是"、"在"、"的"等常见词
- ✅ **更强的可解释性**：每个帖子只需要一个`top_topic_idx`来表示其topic归属

#### 使用方法：

```python
from weibo_thesis.features.topic_features_simplified import (
    SimplifiedTopicFeatureGroup,
    build_simplified_topic_features,
)

# 方法1: 使用FeatureGroup
topic_group = SimplifiedTopicFeatureGroup(n_topics=15)
result = topic_group.build(df, fit=True)

# 方法2: 使用便捷函数
result = build_simplified_topic_features(
    df,
    n_topics=15,
    fit=True,
)

# 输出的特征：
# - topic__top_topic_idx: 帖子最可能属于哪个topic
# - topic__entropy: topic分布的熵（均匀程度）
```

### 2. 4张特征重要性图生成脚本
**文件**: `src/scripts/generate_feature_importance_plots.py`

#### 生成的4张图：

| 图号 | 文件名 | 内容 | 用途 |
|------|--------|------|------|
| 图1 | `feature_importance_with_tfidf_and_topic.png` | TF-IDF（作为一组）+ Topic（作为一组） | 展示完整特征集的贡献 |
| 图2 | `feature_importance_without_text.png` | 没有TF-IDF和Topic | 展示基础特征的贡献 |
| 图3 | `feature_importance_only_tfidf.png` | 只有TF-IDF词项 | 展示TF-IDF各词项的重要性 |
| 图4 | `feature_importance_only_topic.png` | 只有Topic | 展示Topic特征的重要性 |

#### 使用方法：

```bash
cd d:/LearningResources/毕业论文
$env:PYTHONPATH="d:/LearningResources/毕业论文/src"
python src/scripts/generate_feature_importance_plots.py \
    --input experiments/results/model_C_5_95_v1/20260426_210105/data/shap_summary.csv \
    --output experiments/results/model_C_5_95_v1/20260426_210105/plots \
    --model "Model C"
```

#### 或在代码中使用：

```python
from src.scripts.generate_feature_importance_plots import (
    generate_4_feature_importance_plots,
)

paths = generate_4_feature_importance_plots(
    summary_df,  # SHAP summary DataFrame
    output_dir,
    model_name="Model C",
)
```

## 🔄 切换到简化版Topic特征

要在实验中使用简化版Topic特征，需要修改配置或代码：

### 方法1: 修改配置文件
在`model_C.yaml`中添加或修改：

```yaml
topic_features:
  enabled: true
  simplified: true  # 新增：使用简化版
  n_topics: 15
  max_features: 3000
  min_df: 5
  max_df: 0.85
```

### 方法2: 修改runner.py
在`src/weibo_thesis/experiment/runner.py`中，根据配置选择使用哪个Topic特征类。

## 📊 特征对比

| 特征 | 完整版 | 简化版 |
|------|--------|--------|
| Topic概率向量 | 15个特征 | 0个 |
| top_topic_idx | 1个特征 | 1个特征 |
| topic_entropy | 1个特征 | 1个特征 |
| **总计** | **17个** | **2个** |
| 过滤停用词 | ❌ | ✅ |
| 可解释性 | 一般 | 强 |

## 🎯 为什么这样改？

1. **减少特征数量**：15个topic概率特征太多，不利于可视化和解释
2. **避免介词污染**："是"、"在"、"的"等词不应出现在topic中
3. **更清晰的语义**：每个帖子只属于一个主导topic，用`top_topic_idx`表示
4. **便于可视化**：4张图可以分别展示不同特征组的重要性

## 📝 注意事项

1. **简化版仍需训练LDA**：只是不保存所有topic概率，只保存`top_topic_idx`和`topic_entropy`
2. **LDA缓存仍然有效**：缓存的是LDA模型和topic words，不受简化版影响
3. **可以混合使用**：可以在不同实验中使用完整版或简化版Topic特征

## 🔮 后续优化建议

1. **Topic词过滤增强**：可以添加更多停用词列表
2. **Topic聚类**：可以将15个topic聚类成3-5个大类
3. **Topic时间趋势**：分析不同时间段topic分布的变化
4. **Topic与热度的关系**：分析哪些topic更容易成为高热度帖子

---

**创建时间**: 2026-04-26
**修改内容**:
- 创建简化版Topic特征类
- 创建4张特征重要性图生成脚本
- 优化LDA缓存机制
