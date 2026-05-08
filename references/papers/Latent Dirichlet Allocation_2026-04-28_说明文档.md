# Latent Dirichlet Allocation

## 下载原因

你的模型体系中明确使用了 LDA 主题分布特征，因此这篇论文是方法论来源文献，必须补齐。

## 基本信息

- 标题：Latent Dirichlet Allocation
- 作者：David M. Blei, Andrew Y. Ng, Michael I. Jordan
- 年份：2003
- 类型：期刊论文
- 来源：Journal of Machine Learning Research
- URL：https://jmlr.org/papers/v3/blei03a.html
- PDF 文件：`latent_dirichlet_allocation_2003.pdf`
- 元数据依据：JMLR 官方页面、DBLP
- 内容依据：官方 PDF 首页摘要
- 说明依据：JMLR 官方 PDF 摘要 + DBLP 元数据（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

这篇论文是你在模型 B-F 中使用 LDA 主题分布特征的最直接方法来源。它可以支撑“为何将短文本表示为潜在主题混合分布”以及“为什么 LDA 具有较强可解释性”的方法论表述。

## 主要内容摘要

论文提出 LDA 这一层级贝叶斯生成模型，将每篇文档表示为若干潜在主题的混合分布，而每个主题又对应词项概率分布。作者给出变分推断与 EM 参数估计方法，并展示该模型在文档建模、分类和协同过滤中的有效性。对于你的论文，LDA 的核心意义在于把高维词项空间压缩为可解释的主题结构，为热度预测提供“议题层面”的补充表征。
