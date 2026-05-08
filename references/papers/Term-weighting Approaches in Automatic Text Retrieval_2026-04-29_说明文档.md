# Term-weighting Approaches in Automatic Text Retrieval 说明文档

下载日期：2026-04-29

## 基本信息

- 题名：Term-weighting Approaches in Automatic Text Retrieval
- 作者：Gerard Salton, Christopher Buckley
- 期刊：Information Processing & Management
- 年份：1988
- 卷期：24(5)
- 页码：513--523
- DOI：10.1016/0306-4573(88)90021-0
- 本地 PDF：`references/papers/term_weighting_automatic_text_retrieval_1988.pdf`
- BibTeX citekey：`salton1988termweighting`

## 下载原因

本论文第三章需要对 TF-IDF 词项权重的理论依据进行更深入说明。项目中已有社交媒体流行度预测和文本内容建模文献，但缺少一篇专门支撑“词频、逆文档频率与词项区分度”这一基础方法的经典信息检索文献。因此补充 Salton 与 Buckley 的经典论文，用作 TF-IDF 公式与词项加权思想的来源。

## 主要内容

该文系统比较了自动文本检索中的多种词项加权方法，讨论词项在单篇文档中的局部出现频率、在文档集合中的全局区分能力以及长度归一化等因素对文本检索效果的影响。其核心思想与 TF-IDF 的建模逻辑一致：一个词项若在当前文档中频繁出现，同时在整个语料中并不过于普遍，则更能代表该文档的内容差异。

## 在本论文中的用途

本文将其用于支撑 TF-IDF 特征构建段落，说明 TF-IDF 并非简单词频统计，而是结合局部词频与全局逆文档频率的加权表示。该引用可以与 `wang2018learning`、`gao2014effective` 等社交媒体流行度预测文献配合使用：前者提供方法基础，后者说明文本特征在社交媒体关注度预测任务中的应用价值。
