# Whole Pipeline

## 1. 文档范围

本文档描述重构后的**配置驱动机器学习实验框架**的完整流水线。该框架将原有的 A-H 模型训练流程重新实现为模块化、配置驱动的架构。

**核心变更：**
- 原有的 `src/weibo_thesis/features.py`、`src/weibo_thesis/models.py` 等单文件被重构为分层模块
- 实验配置从代码硬编码迁移到 YAML 配置文件
- 新增 `build_feature_sets_v2` 和 `train_model_suite_v2` 函数，在新框架中重新实现了原有逻辑

本轮执行口径：
- 从清洗后数据开始（`data/cleaned/weibo_ai_cleaned.csv`）
- 使用新框架训练模型 A、B、C、D、E、F、G、H
- 标签采用前 20% 方案
- 结果归档到 `experiments/results/`

## 2. 架构总览

### 2.1 分层结构

```
src/weibo_thesis/
├── config/           # 配置层
│   └── loader.py     # YAML 配置加载器
├── data/             # 数据层
│   └── loaders.py    # 数据读取
├── labeling/         # 标签层
│   └── build_labels.py
├── features/         # 特征层 【新增模块化】
│   ├── base.py
│   ├── text_features.py
│   ├── time_features.py
│   ├── stat_features.py
│   ├── sentiment_features.py
│   ├── tfidf_features.py
│   └── feature_sets.py   # 特征集构建器（重构核心）
├── models/           # 模型层 【新增模块化】
│   ├── model_factory.py
│   ├── training.py
│   └── model_trainer.py  # A-H 模型训练器（重构核心）
├── experiment/       # 实验层 【新增】
│   ├── runner.py         # ExperimentRunner 类
│   └── model_suite_runner.py  # run_model_suite 函数
├── evaluation/       # 评估层
│   └── evaluate.py
└── output/           # 输出层
    └── archive.py
```

### 2.2 配置驱动的实验运行

实验通过 YAML 配置文件定义：

```
configs/experiments/
├── model_A.yaml   # Logistic Regression + Feature A
├── model_B.yaml   # XGBoost + Feature A
├── model_C.yaml   # XGBoost + Feature A+B + threshold tuning
├── model_D.yaml   # XGBoost + Feature D
├── model_E.yaml   # XGBoost + Feature A+B + hard negative mining
├── model_F.yaml   # CatBoost + PACK
├── model_G.yaml   # Stacking Ensemble (C + F + H)
└── model_H.yaml   # Two-Stage XGBoost + PACK
```

## 3. 数据清洗阶段

### 3.1 清洗入口脚本

- `data/cleaning_script.py`

作用：
- 读取 `data/raw/` 下的原始微博 CSV
- 调用 `src/weibo_thesis/cleaning.py` 完成清洗

生成文件：
- `data/cleaned/weibo_ai_cleaned.csv` - 清洗后总数据表

### 3.2 清洗后数据读取

- `src/weibo_thesis/data/loaders.py`

作用：
- 读取清洗后 CSV
- 统一数据格式
- 提供 `load_cleaned_data()` 接口

## 4. 标签构建阶段

### 4.1 标签构建文件

- `src/weibo_thesis/labeling/build_labels.py`

作用：
- 使用互动量构造热度标签
- 支持多种标签方法（`hot_binary_v1` 等）
- 执行训练集/测试集分层切分

关键函数：
- `construct_labels()` - 构造热度标签
- `split_dataset()` - 数据集划分
- `LABEL_METHODS` - 支持的标签方法字典

## 5. 特征工程阶段

### 5.1 特征组（Feature Groups）

| 特征组 | 描述 | 对应文件 |
|--------|------|----------|
| TextFeatureGroup | 文本结构特征（长度、标点、URL 等） | `features/text_features.py` |
| TimeFeatureGroup | 时间特征（小时、星期、是否周末等） | `features/time_features.py` |
| StatFeatureGroup | 统计特征（互动量描述性统计） | `features/stat_features.py` |
| SentimentFeatureGroup | 情绪特征 | `features/sentiment_features.py` |
| TfidfFeatureGroup | TF-IDF + SVD 特征 | `features/tfidf_features.py` |

### 5.2 特征集（Feature Sets）

| 特征集 | 包含内容 |
|--------|----------|
| Feature A | TF-IDF + base meta features |
| Feature AB | Feature A + 16 extra text features |
| Feature D | Feature AB + sentiment + SVD + time interactions |
| PACK | All features (同 Feature D) |

### 5.3 特征集构建器

- `src/weibo_thesis/features/feature_sets.py`

核心接口：
```python
def build_feature_sets_v2(
    df: pd.DataFrame,
    fit: bool = True,
    vectorizer: TfidfVectorizer | None = None,
    svd_model: TruncatedSVD | None = None,
    feature_sets: list[str] | None = None,
    sentiment_dir: Path | None = None,
) -> FeatureSetResult
```

返回 `FeatureSetResult`：
- `X_a` - Feature A 矩阵
- `X_ab` - Feature AB 矩阵
- `X_d` - Feature D 矩阵
- `vectorizer` - fitted TF-IDF vectorizer
- `svd_model` - fitted SVD model

## 6. 模型训练阶段

### 6.1 模型配置

- `configs/experiments/model_*.yaml`

```yaml
model:
  model_id: "A"
  name: "logistic_regression"  # 或 xgboost, catboost, stacking, xgboost_two_stage
  feature_set: "A"            # A, AB, D, PACK
  n_estimators: 300
  max_depth: 4
  learning_rate: 0.06
  # ... 其他超参数
```

### 6.2 模型训练器

- `src/weibo_thesis/models/model_trainer.py`

| 模型 | 训练器类 | 特征集 | 特点 |
|------|----------|--------|------|
| A | LogisticRegressionTrainer | A | Logistic Regression |
| B | XGBoostTrainer | A | XGBoost baseline |
| C | XGBoostCThresholder | AB | XGBoost + threshold tuning |
| D | XGBoostTrainer | D | XGBoost + D features |
| E | XGBoostHardNegativeTrainer | AB | XGBoost + hard negative mining |
| F | CatBoostTrainer | PACK | CatBoost |
| G | StackingTrainer | PACK | Stacking (C+F+H) |
| H | TwoStageXGBoostTrainer | PACK | Two-Stage XGBoost |

核心接口：
```python
def train_model_suite_v2(
    feature_result: FeatureSetResult,
    y: np.ndarray,
    include: list[str] | None = None,
) -> dict[str, TrainedModel]
```

### 6.3 堆叠模型特殊处理

模型 G（Stacking）需要在基础模型（C、F、H）训练完成后才能训练。`train_model_suite_v2` 采用两阶段训练策略：
1. 第一阶段：训练所有非堆叠模型
2. 第二阶段：训练堆叠模型

## 7. 实验运行阶段

### 7.1 独立模型运行

```bash
python -m src.scripts.run_model_suite --single model_A
```

使用 `src/weibo_thesis/experiment/model_suite_runner.py` 中的 `run_model_suite()` 函数。

### 7.2 配置驱动的单实验运行

```bash
python -m src.scripts.run_experiment configs/experiments/model_D.yaml
```

使用 `src/weibo_thesis/experiment/runner.py` 中的 `ExperimentRunner` 类。

### 7.3 ExperimentRunner 类

```python
from weibo_thesis.experiment import ExperimentRunner

runner = ExperimentRunner("configs/experiments/model_D.yaml")
result = runner.load_data().build_labels().split_data().build_features().train_model().run()
```

## 8. 评估与归档

### 8.1 评估文件

- `src/weibo_thesis/evaluation/evaluate.py`

计算指标：Precision、Recall、F1、ROC-AUC、PR-AUC

### 8.2 实验归档

- `src/weibo_thesis/output/archive.py`

实验结果自动归档到：
```
experiments/results/{experiment_name}_{experiment_version}/{timestamp}/
├── config.yaml
├── evaluation_metrics.csv
├── label_info.json
└── predictions.csv (可选)
```

## 9. 原有模型 A-H 的新框架执行

### 9.1 运行命令

```bash
# 运行全部 A-H 模型
python -m src.scripts.run_model_suite

# 运行指定模型
python -m src.scripts.run_model_suite --single model_A
python -m src.scripts.run_model_suite --include A B C
```

### 9.2 执行流程

```
1. load_cleaned_data()           # 加载数据
2. construct_labels()             # 构建标签 (hot_binary_v1)
3. split_dataset()                # 划分训练/测试集
4. build_feature_sets_v2()       # 构建特征集 A, AB, D
5. train_model_suite_v2()         # 训练模型 A-H
6. evaluate_binary_classifier()   # 评估每个模型
7. ExperimentArchive.finalize()   # 归档结果
```

### 9.3 最终结果示例

| 模型 | F1 | ROC-AUC |
|------|-----|---------|
| A | 0.4036 | 0.6788 |
| B | 0.3900 | 0.6653 |
| C | 0.4245 | 0.7115 |
| D | 0.4355 | 0.7156 |
| E | 0.4348 | 0.7170 |
| F | 0.1331 | 0.7282 |
| G | 0.4440 | 0.7237 |
| H | 0.3337 | 0.7114 |

## 10. 关键文件索引

### 配置层
- `src/weibo_thesis/config/loader.py` - ExperimentConfig, ModelConfig 等数据类

### 数据层
- `src/weibo_thesis/data/loaders.py` - load_cleaned_data()

### 标签层
- `src/weibo_thesis/labeling/build_labels.py` - construct_labels(), LABEL_METHODS

### 特征层
- `src/weibo_thesis/features/feature_sets.py` - build_feature_sets_v2(), FeatureSetBuilder
- `src/weibo_thesis/features/text_features.py` - TextFeatureGroup
- `src/weibo_thesis/features/time_features.py` - TimeFeatureGroup
- `src/weibo_thesis/features/stat_features.py` - StatFeatureGroup
- `src/weibo_thesis/features/sentiment_features.py` - SentimentFeatureGroup
- `src/weibo_thesis/features/tfidf_features.py` - TfidfFeatureGroup

### 模型层
- `src/weibo_thesis/models/model_trainer.py` - train_model_suite_v2(), MODEL_CONFIGS, StackingModel

### 实验层
- `src/weibo_thesis/experiment/runner.py` - ExperimentRunner
- `src/weibo_thesis/experiment/model_suite_runner.py` - run_model_suite()

### 评估层
- `src/weibo_thesis/evaluation/evaluate.py` - evaluate_binary_classifier()

### 输出层
- `src/weibo_thesis/output/archive.py` - ExperimentArchive

### 配置文件
- `configs/experiments/model_A.yaml` ~ `model_H.yaml`

## 11. 与原架构的对比

| 原架构 | 新架构 | 说明 |
|--------|--------|------|
| `src/weibo_thesis/features.py` | `src/weibo_thesis/features/feature_sets.py` | 单文件 → 模块化 |
| `src/weibo_thesis/models.py` | `src/weibo_thesis/models/model_trainer.py` | 单文件 → 模块化 |
| 硬编码参数 | YAML 配置文件 | 配置驱动 |
| `train_model_suite()` | `train_model_suite_v2()` | 新增 v2 版本 |
| `build_feature_sets()` | `build_feature_sets_v2()` | 新增 v2 版本 |
| 无统一入口 | `ExperimentRunner` | 链式调用 |
| 无归档 | `ExperimentArchive` | 自动归档 |

## 12. 备注

- 新框架保持了原有业务逻辑不变，仅重新组织了代码结构
- 原有 `features.py`、`models.py` 等文件保留用于向后兼容，新代码不依赖它们
- 特征构建和模型训练现在可以通过 YAML 配置独立运行
- 实验结果自动归档到 `experiments/results/` 目录

## 13. 使用说明

本节说明如何在新框架中添加**特征单元**、**特征集**和**模型**，以及如何运行单独或全量实验。

---

### 13.1 添加新的特征单元

特征单元（Feature Unit）是单个特征组中的一个独立特征，例如 `has_url`、`content_length` 等。

**步骤：**

1. **在对应的特征组文件中添加特征计算逻辑**

   例如，在 `src/weibo_thesis/features/text_features.py` 中添加新特征：

   ```python
   def build_text_features(df, enabled_features=None, fit=True):
       # ... 现有代码 ...

       # 新增：添加新特征
       if enabled_features is None or "my_new_feature" in enabled_features:
           features["my_new_feature"] = df["some_column"].apply(my_transform)
   ```

2. **在 `FeatureSetBuilder` 中注册（如果需要在新特征集中使用）**

   编辑 `src/weibo_thesis/features/feature_sets.py`，在 `_build_feature_ab()` 或 `_build_feature_d()` 方法中引用新特征。

3. **验证**

   ```python
   from weibo_thesis.features.feature_sets import build_feature_sets_v2
   result = build_feature_sets_v2(df, fit=True, feature_sets=["AB"])
   print("my_new_feature" in result.extra_column_names)
   ```

---

### 13.2 添加新的特征集

特征集（Feature Set）是由多个特征组组合而成的特征矩阵，例如 Feature A、Feature AB、Feature D。

**步骤：**

1. **在 `FeatureSetBuilder` 中添加新特征集的构建方法**

   编辑 `src/weibo_thesis/features/feature_sets.py`：

   ```python
   def _build_feature_new(self, df, X_base, extra_features, fit, svd_model):
       """构建新特征集 X_new"""
       # 定义新特征集的构建逻辑
       # ...

   def build(self, df, fit=True, vectorizer=None, svd_model=None, feature_sets=None):
       # 在 feature_sets 列表处理中添加新特征集
       if "NEW" in (feature_sets or []):
           X_new, names = self._build_feature_new(df, X_text, extra_features, fit, svd_model)
           results["X_new"] = X_new
   ```

2. **在 `FeatureSetResult` 中添加返回字段**

   ```python
   @dataclass
   class FeatureSetResult:
       X_a: sparse.csr_matrix
       X_ab: sparse.csr_matrix
       X_d: sparse.csr_matrix | None = None
       X_new: sparse.csr_matrix | None = None  # 新增
       # ...
   ```

3. **更新 `build_feature_sets_v2` 函数**

   ```python
   def build_feature_sets_v2(df, fit=True, vectorizer=None, svd_model=None,
                            feature_sets=None, sentiment_dir=None) -> FeatureSetResult:
       builder = FeatureSetBuilder(sentiment_dir=sentiment_dir)
       return builder.build(df, fit=fit, vectorizer=vectorizer,
                          svd_model=svd_model, feature_sets=feature_sets)
   ```

4. **验证**

   ```python
   result = build_feature_sets_v2(df, fit=True, feature_sets=["A", "AB", "NEW"])
   print(result.X_new.shape)
   ```

---

### 13.3 添加新的模型

**步骤：**

1. **在 `src/weibo_thesis/models/model_trainer.py` 中添加模型训练器类**

   ```python
   class MyModelTrainer(BaseModelTrainer):
       """新模型训练器"""

       def __init__(self, config: ModelConfig, base_models=None):
           super().__init__(config)
           self.base_models = base_models or {}

       def train(self, X, y, **kwargs) -> TrainedModel:
           # 实现训练逻辑
           self.model = MyModel(...)
           _fit(self.model, X, y)

           return TrainedModel(
               model_id=self.config.model_id,
               estimator=self.model,
               feature_set=self.config.feature_set,
           )
   ```

2. **在 `MODEL_TRAINERS` 字典中注册**

   ```python
   MODEL_TRAINERS = {
       # ... 现有模型 ...
       "my_model": MyModelTrainer,
   }
   ```

3. **在 `MODEL_CONFIGS` 中添加模型配置**

   ```python
   MODEL_CONFIGS = {
       # ... 现有模型 ...
       "I": {
           "feature_set": "AB",  # 或 "A", "D", "PACK"
           "model_type": "my_model",
           "params": {
               # 模型特定参数
           },
       },
   }
   ```

4. **创建配置文件 `configs/experiments/model_I.yaml`**

   ```yaml
   experiment_name: "model_I"
   experiment_version: "v1"
   description: "My new model with Feature AB"

   labeling:
     method: "hot_binary_v1"
     selection_quantile: 0.8
     label_quantile: 0.8

   model:
     model_id: "I"
     name: "my_model"
     feature_set: "AB"
     # 其他模型参数...

   output_dir: "experiments/results"
   save_predictions: true
   save_model: true
   ```

5. **运行验证**

   ```bash
   python -m src.scripts.run_model_suite --single model_I
   ```

---

### 13.4 运行实验的方式

#### 方式一：运行完整模型套件（A-H）

```bash
python -m src.scripts.run_model_suite
```

会训练并评估所有模型 A-H，结果归档到 `experiments/results/`。

#### 方式二：运行指定模型

```bash
# 单个模型
python -m src.scripts.run_model_suite --single model_D

# 多个模型
python -m src.scripts.run_model_suite --include A B C
```

#### 方式三：使用 YAML 配置运行单实验

```bash
python -m src.scripts.run_experiment configs/experiments/model_D.yaml
```

这会使用 `ExperimentRunner` 类，适合需要精细控制实验参数的场景。

#### 方式四：程序化调用

```python
from weibo_thesis.experiment.model_suite_runner import run_model_suite
from weibo_thesis.config.loader import ExperimentConfig, LabelingConfig

# 方式一：使用默认配置
result = run_model_suite(include_models=["A", "C", "D"])

# 方式二：自定义配置
config = ExperimentConfig(
    experiment_name="my_experiment",
    labeling=LabelingConfig(method="hot_binary_v1", selection_quantile=0.8, label_quantile=0.8),
)
result = run_model_suite(config, include_models=["A", "B"])
```

#### 方式五：使用 ExperimentRunner 链式调用

```python
from weibo_thesis.experiment import ExperimentRunner

runner = (
    ExperimentRunner("configs/experiments/model_D.yaml")
    .load_data()
    .build_labels()
    .split_data()
    .build_features()
    .train_model()
)

metrics = runner.evaluate()
predictions = runner.predict()
result = runner.run()
```

---

### 13.5 快速参考表

| 任务 | 操作位置 | 关键函数/类 |
|------|----------|-------------|
| 添加特征单元 | `features/*.py` | 对应 `build_*_features()` 函数 |
| 添加特征集 | `features/feature_sets.py` | `FeatureSetBuilder._build_feature_*()` |
| 添加模型 | `models/model_trainer.py` | 新增 `*Trainer` 类 + `MODEL_CONFIGS` |
| 运行全量实验 | 命令行 | `python -m src.scripts.run_model_suite` |
| 运行单个模型 | 命令行 | `python -m src.scripts.run_model_suite --single model_X` |
| 使用配置运行 | 命令行 | `python -m src.scripts.run_experiment configs/experiments/model_X.yaml` |
| 程序化运行 | Python | `run_model_suite(config, include_models=["A", "B"])` |

---

### 13.6 注意事项

1. **堆叠模型的依赖顺序**：模型 G（Stacking）依赖 C、F、H 三个基础模型。`train_model_suite_v2` 会自动处理这个依赖关系，先训练非堆叠模型，再训练堆叠模型。如果手动指定 `include_models` 顺序，仍然建议按字母顺序或确保 H 在 G 之前。

2. **特征集的 TF-IDF/SVD 复用**：在构建训练集和测试集特征时，需要将训练集的 `vectorizer` 和 `svd_model` 传给测试集构建函数，确保特征空间一致。

3. **CatBoost 模型 F 的问题**：当前实现中 CatBoost 模型 F 的 F1 分数较低（0.1331），这是因为 CatBoost 的参数可能需要进一步调优。如有需要，可以调整 `MODEL_CONFIGS["F"]["params"]` 中的参数。

4. **配置文件参数**：`configs/experiments/*.yaml` 中的参数会覆盖代码中的默认值。确保新增模型的配置文件包含所有必要的参数。
