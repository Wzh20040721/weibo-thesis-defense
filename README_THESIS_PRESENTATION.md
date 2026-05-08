# 微博热门帖子预测 - 毕业论文答辩展示

## 项目概述

本项目是北京工业大学毕业论文研究项目，研究主题为：**基于社交媒体帖子文本内容特征，预测帖子是否能够成为"爆款"**。研究对象主要聚焦于微博平台中的人工智能相关帖子。

项目已构建完整的实验框架，包括数据爬取、数据预处理、特征工程、多模型训练与评估全流程。

---

## 目录结构

```
├── 数据获取爬虫/              # 微博数据爬取代码
│   └── weibo-crawler-httpx4.0.py
├── data/                     # 数据目录
│   ├── raw/                  # 原始爬取数据
│   │   └── basic_origin_data/    # 按时间分段的微博原始CSV文件
│   └── cleaned/              # 清洗后的数据
│       ├── basic_clean.csv       # 清洗后主数据文件
│       └── sentiment/           # 情感分析结果目录
├── src/                      # 源代码目录
│   ├── weibo_thesis/         # 核心研究框架（模块化代码）
│   │   ├── config/           # 配置加载
│   │   ├── data/            # 数据加载与清洗
│   │   ├── features/        # 特征工程（TF-IDF、文本特征、情感特征等）
│   │   ├── labeling/        # 标签构建
│   │   ├── models/          # 模型工厂与训练器
│   │   ├── evaluation/      # 评估指标
│   │   └── experiment/      # 实验运行器
│   ├── scripts/             # 实验入口脚本
│   │   ├── build_labels_and_features.py    # 构建标签与特征
│   │   ├── run_experiment.py                 # 运行实验
│   │   └── generate_thesis_assets.py        # 生成论文图表
│   └── experiments/         # 实验结果
├── configs/                 # 实验配置文件（YAML格式）
└── README.md                # 本文件
```

---

## 一、数据爬取（程序运行展示）

### 使用方法

数据爬取代码位于 `数据获取爬虫/weibo-crawler-httpx4.0.py`

```bash
# 进入爬虫目录
cd 数据获取爬虫

# 运行爬虫（需要配置cookie和关键词）
python weibo-crawler-httpx4.0.py
```

### 功能说明

- 基于 httpx4.0 的异步微博爬虫
- 支持按关键词、时间范围爬取微博
- 自动存储为 CSV 格式
- 已实现登录态 Cookie 维持

### 原始数据

爬取的原始数据位于 `data/raw/basic_origin_data/`，包含按时间分段存储的微博帖子数据，共覆盖 2012 年至 2025 年的微博数据。

---

## 二、数据预处理（程序运行展示）

### 清洗脚本

数据清洗脚本位于 `src/weibo_thesis/data/cleaning.py`（核心模块）

### 运行预处理

```bash
# 进入项目根目录
cd D:/LearningResources/毕业论文

# 使用Python环境运行数据预处理
python -c "from src.weibo_thesis.data.cleaning import clean_dataset; clean_dataset()"
```

或运行完整流水线：

```bash
python src/scripts/build_labels_and_features.py --config configs/experiments/model_C.yaml
```

### 清洗后数据

清洗后的数据位于 `data/cleaned/basic_clean.csv`，包含统一格式的微博帖子数据。

---

## 三、核心实验框架运行

### 环境配置

```bash
# 安装依赖
pip install -r requirements.txt

# 或使用项目中已有的虚拟环境
source .venv/Scripts/activate
```

### 运行模型实验

```bash
# 运行完整实验
python src/scripts/run_experiment.py --config configs/experiments/model_C.yaml

# 运行消融实验
python src/scripts/run_experiment.py --config configs/experiments/ablations/ablation_no_tfidf.yaml
```

### 生成论文图表

```bash
# 生成第五章所需的实验图表
python src/scripts/generate_thesis_assets.py
```

---

## 四、模型效果（当前最佳）

| 模型 | Precision | Recall | F1 | ROC-AUC |
|------|------------|--------|-----|---------|
| 模型A (Logistic) | 0.2863 | 0.6474 | 0.3970 | 0.6689 |
| 模型B (XGBoost) | 0.2585 | 0.7488 | 0.3843 | 0.6530 |
| 模型C (特征增强) | 0.2989 | 0.7303 | 0.4242 | 0.7131 |
| 模型D (增强单模型) | 0.3235 | 0.6634 | 0.4349 | 0.7205 |
| **模型G (Stacking)** | **0.3342** | **0.6397** | **0.4390** | **0.7212** |

**结论**：在不引入用户画像、粉丝规模等额外信息的情况下，仅依赖文本内容特征可以对微博 AI 话题帖子的爆款潜力进行有效预测。

---

## 五、答辩展示要点

### 1. 数据爬取展示
- 展示微博爬虫代码结构
- 说明原始数据结构
- 演示数据收集规模

### 2. 数据预处理展示
- 展示清洗脚本逻辑
- 展示清洗前后数据对比
- 说明数据规模

### 3. 特征工程展示
- 文本结构特征（长度、标点、问号等）
- 情绪特征（SnowNLP情感分析）
- TF-IDF特征（LDA主题降维）
- 时间特征

### 4. 模型效果展示
- A/B/C作为主线对比
- 消融实验说明各特征组贡献
- SHAP可解释性分析

---

## 联系方式

项目作者：Wzh20040721
GitHub仓库：https://github.com/Wzh20040721/weibo-thesis-defense