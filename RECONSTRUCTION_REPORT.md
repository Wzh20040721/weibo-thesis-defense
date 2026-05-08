# 微博热度预测实验框架

## 1. 重构概述

本项目已重构为**配置驱动的机器学习实验框架**，专门服务于微博帖子热度预测任务。

### 1.1 主要变化

**旧结构问题**：
- 所有逻辑混在单一脚本中
- 特征构建、标签定义、模型训练耦合严重
- 新增特征/模型需要大量代码修改
- 实验结果缺乏统一归档

**新结构优势**：
- 配置与实现分离：通过 YAML 配置文件控制实验
- 模块化设计：数据层、标签层、特征层、模型层、实验层、输出层清晰分离
- 独立特征组：每个特征组可独立开关
- 自动实验归档：每次实验自动保存完整配置和结果
- 便于消融实验：轻松切换特征组合、模型类型、标签定义

### 1.2 保留的旧逻辑

以下旧项目核心逻辑已保留并迁移到新结构：

| 旧模块 | 新位置 | 说明 |
|--------|--------|------|
| `cleaning.py` | `src/weibo_thesis/data/cleaning.py` | 数据清洗逻辑完全保留 |
| `labeling.py` | `src/weibo_thesis/labeling/build_labels.py` | 标签构建方法 `hot_binary_v1` 保留 |
| `features.py` | `src/weibo_thesis/features/` | 原有特征逻辑保留，新增特征组结构 |
| `models.py` | `src/weibo_thesis/models/` | 原有模型训练逻辑保留，新增模型工厂 |
| `evaluate.py` | `src/weibo_thesis/evaluation/evaluate.py` | 评估指标计算保留 |
| `run_full_experiment.py` | `src/scripts/run_model_suite.py` | 模型套件运行脚本 |

---

## 2. 项目目录结构

```
D:\LearningResources\毕业论文\
├── configs/                              # 【新增】配置文件目录
│   └── experiments/                      # 【新增】实验配置
│       ├── binary_hot_v1.yaml           # 【新增】默认二分类配置
│       ├── logistic_baseline.yaml        # 【新增】逻辑回归基线配置
│       ├── model_A.yaml                 # 【新增】模型 A 配置
│       ├── model_B.yaml                 # 【新增】模型 B 配置
│       ├── model_C.yaml                 # 【新增】模型 C 配置
│       ├── model_D.yaml                 # 【新增】模型 D 配置
│       ├── model_E.yaml                 # 【新增】模型 E 配置
│       ├── model_F.yaml                 # 【新增】模型 F 配置
│       ├── model_G.yaml                 # 【新增】模型 G 配置
│       ├── model_H.yaml                 # 【新增】模型 H 配置
│       └── full_model_suite.yaml       # 【新增】完整模型套件配置
├── data/                                # 已有目录
│   ├── raw/                            # 原始微博CSV
│   └── cleaned/                        # 清洗后数据
├── src/
│   ├── scripts/                         # 【新增】运行脚本
│   │   ├── run_experiment.py           # 【新增】单实验运行脚本
│   │   └── run_model_suite.py          # 【新增】模型套件运行脚本
│   └── weibo_thesis/                   # 核心框架代码
│       ├── __init__.py                 # 【重组】包入口
│       ├── paths.py                    # 【遗留】路径配置
│       ├── config/                      # 【新增】配置管理
│       │   └── loader.py               # 【新增】配置加载器
│       ├── data/                        # 【新增】数据层
│       │   ├── __init__.py
│       │   ├── loaders.py              # 【新增】数据加载
│       │   └── cleaning.py             # 【新增】数据清洗（封装）
│       ├── labeling/                   # 【新增】标签层
│       │   ├── __init__.py
│       │   └── build_labels.py         # 【新增】标签构建方法
│       ├── features/                   # 【新增】特征层
│       │   ├── __init__.py
│       │   ├── base.py                # 【新增】特征组基类
│       │   ├── text_features.py        # 【新增】文本特征组
│       │   ├── time_features.py        # 【新增】时间特征组
│       │   ├── stat_features.py       # 【新增】统计特征组
│       │   ├── sentiment_features.py   # 【新增】情绪特征组
│       │   └── tfidf_features.py       # 【新增】TF-IDF特征组
│       ├── models/                      # 【新增】模型层
│       │   ├── __init__.py
│       │   ├── model_factory.py        # 【新增】模型工厂
│       │   └── training.py             # 【新增】训练工具
│       ├── evaluation/                 # 【新增】评估层
│       │   ├── __init__.py
│       │   └── evaluate.py             # 【新增】评估指标
│       ├── experiment/                 # 【新增】实验层
│       │   ├── __init__.py
│       │   ├── runner.py              # 【新增】实验运行器
│       │   └── model_suite_runner.py   # 【新增】模型套件运行器
│       └── output/                    # 【新增】输出归档层
│           ├── __init__.py
│           └── archive.py             # 【新增】结果归档
├── experiments/                         # 已有目录
│   └── results/                       # 实验结果（按时间归档）
└── thesis/                            # 论文目录（不动）
```

### 2.1 目录分类说明

| 类别 | 目录/文件 | 说明 |
|------|-----------|------|
| **【遗留】** | `src/weibo_thesis/paths.py` | 原有项目路径配置 |
| **【新增】** | `configs/` | 新增的配置文件目录 |
| **【新增】** | `src/scripts/` | 新增的运行脚本 |
| **【新增】** | `src/weibo_thesis/config/` | 新增配置管理 |
| **【新增】** | `src/weibo_thesis/data/` | 新增数据层 |
| **【新增】** | `src/weibo_thesis/labeling/` | 新增标签层 |
| **【新增】** | `src/weibo_thesis/features/` | 新增特征层（结构化特征组） |
| **【新增】** | `src/weibo_thesis/models/` | 新增模型层（工厂模式） |
| **【新增】** | `src/weibo_thesis/evaluation/` | 新增评估层 |
| **【新增】** | `src/weibo_thesis/experiment/` | 新增实验层 |
| **【新增】** | `src/weibo_thesis/output/` | 新增输出归档层 |

---

## 3. 各层职责说明

### 3.1 配置层 (`config/`)

**作用**：集中管理所有实验配置

**配置内容**：
```yaml
experiment_name: "binary_hot_v1"     # 实验名称
experiment_version: "v1"           # 实验版本
description: "实验描述"              # 实验描述

labeling:
  method: "hot_binary_v1"           # 标签构建方法
  selection_quantile: 0.8            # 校准子集选择分位数
  label_quantile: 0.8                # 标签分位数

features:
  text_features:
    enabled: true                   # 是否启用本组
    features:                      # 单独特征开关
      text_length: true
      question_count: true
  time_features:
    enabled: true
  stat_features:
    enabled: false
  sentiment_features:
    enabled: true
  tfidf:
    enabled: true
    max_features: 1000             # TF-IDF参数
    use_svd: true
    svd_components: 20

data_split:
  test_size: 0.2
  random_state: 42
  stratify: true

model:
  model_id: "A"                    # 模型标识（A-H）
  name: "logistic_regression"       # 模型名称
  feature_set: "A"                  # 特征集
  n_estimators: 300                 # 模型参数
  prediction_threshold: 0.47         # 预测阈值（部分模型需要）

output_dir: "experiments/results"
save_predictions: true
save_model: false
save_plots: true
```

### 3.2 数据层 (`data/`)

**职责**：
- 加载原始 CSV 文件
- 加载清洗后的基础表
- 提供数据清洗功能

**关键函数**：
```python
from weibo_thesis.data import load_cleaned_data, load_raw_csvs, clean_weibo_dataframe

# 加载清洗后的基础表
df = load_cleaned_data()

# 加载原始CSV
files, df = load_raw_csvs("data/raw/")

# 清洗数据
cleaned = clean_weibo_dataframe(raw_df)
```

### 3.3 标签层 (`labeling/`)

**职责**：独立于特征层构建标签

**标签构建方法**：

| 方法名 | 说明 |
|--------|------|
| `hot_binary_v1` | 默认方法：熵权热度分数，前20%为热门 |
| `hot_binary_top5` | 严格top-5%选择，用于敏感度分析 |

**使用方式**：
```python
from weibo_thesis.labeling import construct_labels, build_labels

# 使用 construct_labels 统一入口
labeled_df, weights, threshold = construct_labels(
    df,
    method="hot_binary_v1",
    selection_quantile=0.8,  # 校准子集
    label_quantile=0.8        # 热门阈值
)

# 直接使用特定方法
labeled_df, weights, threshold = build_labels(
    df,
    selection_quantile=0.8,
    label_quantile=0.8,
)
```

### 3.4 特征层 (`features/`)

**职责**：构建各类特征矩阵

**特征组结构**：

```
特征组 (FeatureGroup)
├── TextFeatureGroup      # 文本特征
├── TimeFeatureGroup      # 时间特征
├── StatFeatureGroup      # 统计特征
├── SentimentFeatureGroup # 情绪特征
└── TfidfFeatureGroup     # TF-IDF特征
```

**单独特征函数**：

每个特征组包含多个单独特征，可独立控制：

| 特征组 | 单独特征 |
|--------|----------|
| TextFeatureGroup | text_length, question_count, exclaim_count, sentence_count, avg_sentence_length, punctuation_count, punctuation_density, has_link, mention_count, topic_count, digit_count, token_count, type_token_ratio, ai_term_count, positive_hint_count, negative_hint_count |
| TimeFeatureGroup | dayofweek, is_am, is_weekend, is_holiday |
| StatFeatureGroup | comment_num, star_num, retweet_num, log_comment, log_star, log_retweet, total_engagement, engagement_ratio_* |
| SentimentFeatureGroup | sentiment_score, sentiment_index_daily, sentiment_index_monthly_mean |

**使用示例**：
```python
from weibo_thesis.features import (
    build_text_features,
    build_time_features,
    build_tfidf_features,
)

# 构建文本特征
text_result = build_text_features(df, enabled_features={"text_length": True, ...})

# 构建TF-IDF特征（自动避免数据泄漏：先fit训练集，再transform测试集）
train_tfidf, train_names, _, vec, svd = build_tfidf_features(train_df, fit=True)
test_tfidf, test_names, _, _, _ = build_tfidf_features(test_df, fit=False, vectorizer=vec, svd=svd)
```

### 3.5 模型层 (`models/`)

**职责**：创建和训练模型

**支持的模型**：

| 模型名 | 说明 |
|--------|------|
| `xgboost` | XGBoost 分类器 |
| `lightgbm` | LightGBM 分类器 |
| `logistic_regression` | 逻辑回归 |
| `random_forest` | 随机森林 |

**使用示例**：
```python
from weibo_thesis.models import create_model

model = create_model(
    name="xgboost",
    n_estimators=300,
    max_depth=4,
    learning_rate=0.06,
)
model.fit(X_train, y_train)
```

**原始模型 A-H**：

| 模型 | 类型 | 关键参数 |
|------|------|----------|
| A | LogisticRegression | Feature A, class_weight=balanced |
| B | XGBoost | Feature A, n_estimators=40 |
| C | XGBoost | Feature A+B, threshold=0.47 |
| D | XGBoost | Feature D, +SVD |
| E | XGBoost | Feature A+B, hard_negative_mining |
| F | CatBoost | PACK features |
| G | Stacking | C+F+H base models |
| H | Two-Stage | PACK, target_recall=0.98 |

### 3.6 实验层 (`experiment/`)

**职责**：整合完整实验流程

**流程**：
1. 加载配置
2. 加载数据
3. 构建标签
4. 切分数据
5. 构建特征
6. 训练模型
7. 评估结果
8. 自动归档

**使用示例**：
```python
from weibo_thesis import run_experiment

result = run_experiment("configs/experiments/binary_hot_v1.yaml")

print(f"测试集F1: {result.metrics['f1']:.4f}")
print(f"结果保存在: {result.archive_path}")
```

### 3.7 输出归档层 (`output/`)

**职责**：自动归档实验结果

**归档结构**：
```
experiments/results/{experiment_name}_{version}/{timestamp}/
├── configs/
│   ├── experiment_config.yaml      # 完整配置快照
│   └── label_info.yaml           # 标签配置
├── metrics/
│   └── evaluation_metrics.csv    # 评估指标
├── predictions/                  # 预测结果
├── models/                     # 保存的模型
├── plots/                      # 生成的图表
├── logs/
│   └── experiment_log.txt       # 运行日志
└── metadata.json               # 实验元数据
```

---

## 4. 模型 A-H 配置

项目保留了原始的模型 A-H，每个模型都有独立的 YAML 配置文件：

| 模型 | 配置文件 | 特征集 | 说明 |
|------|----------|--------|------|
| A | `model_A.yaml` | Feature A | LogisticRegression + TF-IDF + 基本时间特征 |
| B | `model_B.yaml` | Feature A | XGBoost baseline, n_estimators=40 |
| C | `model_C.yaml` | Feature A+B | XGBoost + 预测阈值调优 (threshold=0.47) |
| D | `model_D.yaml` | Feature D | XGBoost + SVD + 情绪特征 |
| E | `model_E.yaml` | Feature A+B | XGBoost + 困难负样本挖掘 |
| F | `model_F.yaml` | PACK | CatBoost + 完整特征集 |
| G | `model_G.yaml` | PACK | Stacking Ensemble (C+F+H) |
| H | `model_H.yaml` | PACK | Two-Stage XGBoost (目标召回率=0.98) |

**特征集说明**：
- **Feature A**: TF-IDF + 基本时间特征 (dayofweek, is_am, is_weekend)
- **Feature A+B**: TF-IDF + 基本时间 + 扩展文本特征 (16个文本特征)
- **Feature D**: A+B + SVD降维 (20维) + 情绪特征
- **PACK**: 完整特征集 (A+B + SVD + 情绪 + 节假日)

**使用方式**：

```bash
# 运行完整模型套件 (A-H)
python src/scripts/run_model_suite.py

# 运行单个模型
python src/scripts/run_model_suite.py --single model_C

# 指定要运行的模型
python src/scripts/run_model_suite.py --models A B C

# 使用特定配置文件
python src/scripts/run_model_suite.py --config configs/experiments/model_D.yaml

# 列出可用模型
python src/scripts/run_model_suite.py --list-models

# 列出可用配置预设
python src/scripts/run_model_suite.py --list-presets
```

---

## 5. 如何使用

### 5.1 运行实验

**方式一：使用单实验脚本 (新框架)**

```bash
# 使用配置文件
python src/scripts/run_experiment.py configs/experiments/binary_hot_v1.yaml

# 使用预置配置
python src/scripts/run_experiment.py --preset binary_hot_v1

# 查看可用预置
python src/scripts/run_experiment.py --list-presets
```

**方式二：使用模型套件脚本 (运行 A-H)**

```bash
# 运行完整模型套件
python src/scripts/run_model_suite.py

# 运行单个模型
python src/scripts/run_model_suite.py --single model_C

# 运行多个指定模型
python src/scripts/run_model_suite.py --models A B C
```

### 5.2 编写新的配置文件

创建 `configs/experiments/my_experiment.yaml`：

```yaml
experiment_name: "my_experiment"
experiment_version: "v1"
description: "我的自定义实验"

labeling:
  method: "hot_binary_v1"
  selection_quantile: 0.8
  label_quantile: 0.8

features:
  text_features:
    enabled: true
    features:
      text_length: true
      question_count: true
  time_features:
    enabled: true
  stat_features:
    enabled: false
  sentiment_features:
    enabled: true
  tfidf:
    enabled: true
    max_features: 500
    use_svd: true
    svd_components: 20

model:
  name: "xgboost"
  n_estimators: 200
  max_depth: 3

output_dir: "experiments/results"
```

### 5.3 编程方式运行实验

```python
from weibo_thesis import ExperimentRunner, ExperimentConfig, LabelingConfig, ModelConfig

# 创建配置对象
config = ExperimentConfig(
    experiment_name="my_experiment",
    labeling=LabelingConfig(method="hot_binary_v1"),
    model=ModelConfig(name="xgboost", n_estimators=200),
)

# 运行实验
runner = ExperimentRunner(config)
result = runner.run()

# 查看结果
print(f"测试集F1: {result.metrics['f1']:.4f}")
print(f"结果保存在: {result.archive_path}")
```

---

## 6. 新增组件指南

### 6.1 新增标签构建方法

在 `src/weibo_thesis/labeling/build_labels.py` 中：

1. 实现新的标签构建函数：
```python
def build_custom_labels(
    df: pd.DataFrame,
    *,
    custom_param: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """自定义标签构建方法"""
    # 1. 基于 df 构建标签
    # 2. 计算权重
    # 3. 计算阈值
    # 4. 返回 (labeled_df, weights, threshold)
```

2. 注册到 LABEL_METHODS：
```python
LABEL_METHODS["custom_v1"] = {
    "func": build_custom_labels,
    "params": {"custom_param": 0.5},
    "description": "自定义标签方法",
}
```

#### 示例：hot_binary_followers 方法

`hot_binary_followers` 是一种基于发帖人粉丝数量分组的热度标签构建方法，适用于研究不同粉丝规模用户的内容热度分布。

**核心思想**：
1. 按发帖人粉丝数量进行分组
2. 在每个分组内独立应用 v1 熵权热度计算
3. 使用全局平均阈值进行标签判定

**使用方法**：

方式一：通过配置文件（推荐）
```yaml
# configs/experiments/binary_hot_followers.yaml
labeling:
  method: "hot_binary_followers"
  selection_quantile: 0.8      # v1 参数：校准子集选择分位数
  label_quantile: 0.8          # v1 参数：热度标签分位数
  group_boundaries: [1000, 10000, 100000, 1000000]  # 分组边界
```

方式二：通过代码调用
```python
from weibo_thesis.labeling.build_labels import build_labels_by_followers

labeled_df, weights, threshold = build_labels_by_followers(
    df,
    selection_quantile=0.8,
    label_quantile=0.8,
    group_boundaries=[1000, 10000, 100000, 1000000],
)
```

方式三：通过 construct_labels 统一接口
```python
from weibo_thesis.labeling.build_labels import construct_labels

labeled_df, weights, threshold = construct_labels(
    df,
    method="hot_binary_followers",
    selection_quantile=0.8,
    label_quantile=0.8,
    group_boundaries=[1000, 10000, 100000, 1000000],
)
```

**参数说明**：
- `selection_quantile`: 校准子集选择分位数，默认为 0.8（选择总互动量前 20% 的帖子）
- `label_quantile`: 热度标签分位数，默认为 0.8（每组内热度得分前 20% 标记为高热度）
- `group_boundaries`: 分组边界列表，如 `[1000, 10000, 100000]` 创建 4 个分组：
  - Group 0: 粉丝数 < 1000
  - Group 1: 1000 ≤ 粉丝数 < 10000
  - Group 2: 10000 ≤ 粉丝数 < 100000
  - Group 3: 粉丝数 ≥ 100000

**返回结果**：
- `labeled_df`: 带标签的 DataFrame，包含 `heat_score`、`is_hot`、`follower_group` 列
- `weights`: 各分组的熵权权重字典
- `threshold`: 平均热度阈值

**运行实验**：
```bash
cd d:/LearningResources/毕业论文
python src/scripts/run_experiment.py --config configs/experiments/binary_hot_followers.yaml
```

### 6.2 新增特征组

1. 创建新文件 `src/weibo_thesis/features/my_features.py`：
```python
from dataclasses import dataclass
from .base import FeatureGroup, FeatureResult, register_feature_group

@register_feature_group
@dataclass
class MyFeatureGroup(FeatureGroup):
    name: str = "my_features"

    def build(self, df, fit=True, **kwargs):
        # 构建特征
        features = ...
        return FeatureResult(
            matrix=features,
            feature_names=[...],
        )

    def get_feature_names(self):
        return [...]
```

2. 在 `features/__init__.py` 中导出

### 6.3 新增单独特征

在现有特征组中添加新函数，或在 `build()` 方法中增加新特征。

### 6.4 新增模型

在 `src/weibo_thesis/models/model_factory.py` 中：

1. 创建模型包装类：
```python
class MyModelWrapper(BinaryClassificationModel):
    def __init__(self, config):
        self.config = config
        self.model = None

    def fit(self, X, y, **kwargs):
        # 实现训练
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
```

2. 注册模型：
```python
ModelFactory.register_model("my_model", MyModelWrapper)
```

---

## 7. 与旧项目逻辑的对应关系

### 7.1 遗留模块（保持原样，可直接使用）

以下模块是**原有项目代码**，功能保持不变，直接可用：

| 遗留模块 | 位置 | 功能 |
|----------|------|------|
| 路径配置 | `src/weibo_thesis/paths.py` | `project_paths()` |

### 7.2 新增模块（配置驱动的新框架）

以下模块是**新增的重构代码**，用于配置驱动的实验：

| 新模块 | 位置 | 功能 |
|--------|------|------|
| 配置加载 | `src/weibo_thesis/config/loader.py` | `ExperimentConfig`, YAML加载 |
| 数据层 | `src/weibo_thesis/data/` | 封装的数据加载接口 |
| 标签层 | `src/weibo_thesis/labeling/` | `construct_labels()` 统一入口 |
| 特征层 | `src/weibo_thesis/features/` | 特征组结构 |
| 模型层 | `src/weibo_thesis/models/` | `create_model()` 工厂 |
| 评估层 | `src/weibo_thesis/evaluation/` | 新评估函数 |
| 实验层 | `src/weibo_thesis/experiment/` | `run_experiment()` |
| 输出归档 | `src/weibo_thesis/output/` | `ExperimentArchive` |

### 7.3 使用建议

**对于模型 A-H 的训练**：使用新框架的模型套件运行器
```python
from weibo_thesis.experiment.model_suite_runner import run_model_suite

result = run_model_suite("configs/experiments/full_model_suite.yaml")
```

**对于新实验**：使用新增的配置驱动框架
```python
from weibo_thesis import run_experiment

result = run_experiment("configs/experiments/binary_hot_v1.yaml")
```

---

## 8. 注意事项

### 8.1 数据泄漏风险

- TF-IDF 必须先在训练集 fit，再在测试集 transform
- 标签构建必须在切分前完成
- 特征统计（如均值填充）必须基于训练集

### 8.2 随机性控制

所有随机操作使用固定种子（默认 `random_state=42`）以确保可复现。

### 8.3 缓存管理

修改以下内容后需要清除缓存：
- TF-IDF 参数
- 特征构建逻辑
- 数据版本

缓存目录：`experiments/analysis/cache/`

---

## 9. 快速参考

### 常用命令

```bash
# 单实验运行
python src/scripts/run_experiment.py configs/experiments/binary_hot_v1.yaml
python src/scripts/run_experiment.py --preset binary_hot_v1

# 模型套件运行
python src/scripts/run_model_suite.py                    # 运行全部 A-H
python src/scripts/run_model_suite.py --single model_C   # 运行单个模型
python src/scripts/run_model_suite.py --models A B C     # 运行指定模型

# 列出可用选项
python src/scripts/run_model_suite.py --list-models
python src/scripts/run_model_suite.py --list-presets
```

### 常用导入

```python
from weibo_thesis import (
    # 配置
    ExperimentConfig, LabelingConfig, ModelConfig,
    # 数据
    load_cleaned_data,
    # 标签
    construct_labels, build_labels, split_dataset,
    # 特征（新增特征组）
    build_text_features, build_time_features, build_tfidf_features,
    # 模型
    create_model,
    # 评估
    evaluate_binary_classifier,
    # 实验
    run_experiment, ExperimentRunner,
    # 归档
    ExperimentArchive,
)

# 原有模块仍可用
from weibo_thesis import (
    build_feature_sets,  # 来自 features.py
    train_model_suite,   # 来自 models.py
    TrainedModel, FeaturePack,
)
```

---

## 10. 后续维护建议

1. **配置文件命名规范**：`model_{ID}.yaml` 或 `{实验名称}_{版本}.yaml`
2. **实验结果归档**：每次实验结果自动归档到 `experiments/results/`
3. **消融实验**：创建多个配置文件，只修改需要对比的组件
4. **文档更新**：每次新增组件后更新本文档
5. **代码组织**：保持 `src/weibo_thesis/` 下原有模块不变，新增功能放在新模块中
