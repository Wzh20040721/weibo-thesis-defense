# Shallow Reading with Deep Learning Predicting Popularity of Online Content Using Only its Title

## 下载原因

这篇论文和你的研究主线高度契合，因为它证明了即使只使用标题文本，也能够对内容热度做出有效预测，是“文本本身具有传播预测力”的直接证据。

## 基本信息

- 标题：Shallow reading with Deep Learning: Predicting popularity of online content using only its title
- 作者：Wojciech Stokowiec, Tomasz Trzcinski, Krzysztof Wolk, Krzysztof Marasek, Przemyslaw Rokita
- 年份：2017
- 类型：预印本
- 来源：arXiv
- DOI：10.48550/arXiv.1707.06806
- PDF 文件：`shallow_reading_deep_learning_online_content_title_2017.pdf`
- 元数据依据：arXiv 页面与 PDF 首页信息
- 内容依据：arXiv PDF 首页摘要与导论
- 说明依据：arXiv 摘要与 PDF 首页（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

你的论文并不只看标题，而是使用完整微博文本及其派生特征；因此，这篇文章可以作为更强论证链中的一个极端情形：如果仅标题都能体现热度差异，那么完整文本及其结构化特征更有研究价值。

## 主要内容摘要

论文提出基于双向 LSTM 的方法，仅利用标题文本预测新闻文章或新闻视频在社交媒体中的传播表现。作者在两个数据集上评估模型，并报告相较传统浅层方法有明显提升，同时指出预训练词向量在样本较小时能进一步改善效果。该研究最重要的启发是，标题这类短文本表征本身已经携带了可被模型学习的传播潜力信号。
