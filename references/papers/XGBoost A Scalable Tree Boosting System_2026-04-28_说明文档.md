# XGBoost A Scalable Tree Boosting System

## 下载原因

你的正式实验主线模型广泛使用 XGBoost，因此需要补充其标准方法论文，作为模型设计、效率与性能优势的来源依据。

## 基本信息

- 标题：XGBoost: A Scalable Tree Boosting System
- 作者：Tianqi Chen, Carlos Guestrin
- 年份：2016
- 类型：会议论文
- 来源：Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining
- DOI：10.1145/2939672.2939785
- PDF 文件：`xgboost_scalable_tree_boosting_system_2016.pdf`
- 元数据依据：Crossref DOI 元数据
- 内容依据：arXiv PDF 首页摘要与导论
- 说明依据：arXiv 摘要 + Crossref 元数据（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

这篇论文可以直接用于方法章节和实验章节中解释：为什么在混合高维文本特征与结构化特征的场景里，XGBoost 是一个性能稳定且工程上可扩展的选择。

## 主要内容摘要

论文提出可扩展的梯度提升树系统 XGBoost，重点贡献包括对稀疏数据友好的学习算法、近似分裂的加权分位数草图，以及围绕缓存访问、压缩和分片设计的系统优化。作者强调，XGBoost 在资源受限和大规模数据场景下都能提供优良性能。对你的论文而言，它既是模型选型的直接依据，也有助于解释为何 XGBoost 能很好兼容 TF-IDF、LDA 与多类结构化特征。
