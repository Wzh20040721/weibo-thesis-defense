# TF-IDF特征聚合和Topic展示功能更新说明

## 修改概述

为了解决SHAP特征重要性可视化中TF-IDF特征占据太多位置的问题，以及展示topic信息，我做了以下修改：

### 1. 创建了新的explain模块
**文件**: `src/weibo_thesis/explain.py`

这个模块提供了以下功能：

- `aggregate_xgboost_shap_summary()`: 计算XGBoost模型的SHAP摘要
- `summarize_shap_feature_groups()`: 将特征聚合为特征组（**TF-IDF词项被聚合为一个组**）
- `export_feature_importance_bar()`: 导出特征重要性条形图（支持自动标签转换）
- `plot_feature_group_comparison()`: 绘制特征组对比图
- `export_tree_shap_summary()`: 导出SHAP摘要图

### 2. 主要功能特性

#### 2.1 TF-IDF特征自动聚合
- 所有 `tfidf__word__*` 特征被聚合为一个 "text_tfidf" 组
- 所有 `tfidf__svd__*` 特征被聚合为一个 "text_svd" 组
- 所有 `topic__*` 特征被聚合为一个 "topic_features" 组

#### 2.2 可读的标签转换
在可视化时，特征名称会自动转换为更易读的格式：
- `tfidf__word__xxx` → **"TF-IDF词项组"**
- `tfidf__svd__xx` → **"SVD成分 (xx)"**
- `topic__xxx` → **"主题: xxx"**
- `meta__xxx` → **"时间特征: xxx"**
- `extra__xxx` → **"文本特征: xxx"**

#### 2.3 Topic信息展示
- Topic特征现在作为一个整体展示
- 可以通过 `get_topic_words_summary()` 函数获取每个topic的关键词
- Topic特征的名称会包含其主题信息

### 3. 更新的文件

#### 3.1 `src/scripts/generate_thesis_assets.py`
- 添加了特征组汇总图的生成
- 新增输出文件：
  - `model_c_shap_feature_group_summary.csv`
  - `model_c_shap_feature_group_importance.png`
- 启用了 `show_group_label=True` 参数

#### 3.2 `src/scripts/run_full_experiment.py`
- 更新了特征组可视化函数
- 使用 `plot_feature_group_comparison()` 替代原来的 `export_feature_importance_bar()`

## 使用方法

### 基本用法

```python
from weibo_thesis.explain import (
    aggregate_xgboost_shap_summary,
    summarize_shap_feature_groups,
    export_feature_importance_bar,
    plot_feature_group_comparison,
)

# 1. 计算SHAP摘要
summary_df = aggregate_xgboost_shap_summary(
    model,
    X_test,
    feature_names,
    labels=labels,
)

# 2. 聚合特征组（TF-IDF作为整体）
feature_group_df = summarize_shap_feature_groups(summary_df, tfidf_aggregate=True)

# 3. 生成特征组对比图
plot_feature_group_comparison(
    feature_group_df,
    output_path="output/shap_feature_groups.png",
    title="特征组重要性对比",
)

# 4. 生成Top特征图（TF-IDF显示为一个条目）
export_feature_importance_bar(
    summary_df,
    output_path="output/shap_top_features.png",
    metric="mean_abs_shap",
    top_n=15,
    title="Top 15 特征重要性",
    show_group_label=True,
)
```

### 论文写作使用示例

```python
# 在 generate_thesis_assets.py 或 run_full_experiment.py 中：

# 生成SHAP摘要
summary_df = aggregate_xgboost_shap_summary(
    model_c,
    train_pack.X_ab,
    train_pack.feature_names_ab,
    labels=train_df["is_hot"],
)

# 聚合特征组
feature_group_df = summarize_shap_feature_groups(summary_df)

# 生成特征组对比图（用于论文正文）
feature_group_fig = plot_feature_group_comparison(
    feature_group_df,
    output_path="output/chapter5/shap_feature_group_importance.png",
    title="图 X-X 模型C特征组贡献（TF-IDF聚合）",
)

# 生成Top特征图（用于补充材料）
top_features_fig = export_feature_importance_bar(
    summary_df,
    output_path="output/chapter5/shap_top_features.png",
    metric="mean_abs_shap",
    top_n=15,
    title="图 X-X 模型C Top 15特征SHAP重要性",
    show_group_label=True,
)
```

## 可视化效果

### 特征组对比图
- 显示每个特征组的SHAP值总和
- TF-IDF词项作为一个整体（"text_tfidf"）显示
- 其他特征组单独显示

### Top特征重要性图
- 显示Top N个最重要的特征
- TF-IDF词项特征显示为一个条目："TF-IDF词项组"
- Topic特征显示为："主题: xxx"
- 其他特征显示为："文本特征: xxx" 或 "时间特征: xxx"

## 注意事项

1. **确保使用最新的explain模块**：所有新功能都在 `src/weibo_thesis/explain.py` 中实现

2. **TF-IDF聚合是默认行为**：`summarize_shap_feature_groups()` 默认将TF-IDF词项聚合为一个组

3. **标签转换需要启用**：`export_feature_importance_bar()` 需要设置 `show_group_label=True` 才能显示可读的标签

4. **Topic信息**：如果需要显示每个topic的关键词，可以使用 `get_topic_words_summary()` 函数

## 测试验证

运行以下命令测试模块功能：

```bash
cd d:/LearningResources/毕业论文
$env:PYTHONPATH="d:/LearningResources/毕业论文/src"
python src/weibo_thesis/explain_usage_example.py
```

这将验证：
- 模块可以正常导入
- TF-IDF特征被正确聚合
- Topic信息被正确显示
- 特征组对比图可以正常生成

## 后续优化建议

1. **添加更多特征组**：可以根据需要添加更多特征组的聚合逻辑

2. **自定义标签映射**：可以扩展 `_pretty_feature_name()` 函数来支持更多特征名称的转换

3. **交互式可视化**：可以考虑添加交互式可视化功能，使用Plotly等库

4. **Topic关键词展示**：可以进一步优化topic特征的展示，显示每个topic的top关键词

## 相关文件

- 主模块：`src/weibo_thesis/explain.py`
- 使用示例：`src/weibo_thesis/explain_usage_example.py`
- 更新的脚本：
  - `src/scripts/generate_thesis_assets.py`
  - `src/scripts/run_full_experiment.py`

---

**创建时间**: 2026-04-26
**修改内容**:
- 创建explain模块，实现TF-IDF特征聚合和Topic展示功能
- 更新generate_thesis_assets.py，添加特征组汇总图
- 更新run_full_experiment.py，使用新的可视化函数
