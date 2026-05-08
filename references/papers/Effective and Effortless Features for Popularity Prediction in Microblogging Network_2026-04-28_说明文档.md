# Effective and Effortless Features for Popularity Prediction in Microblogging Network

## 下载原因

这篇论文非常适合补充你关于“特征工程”的综述，因为它明确讨论了哪些特征既有效又低成本，能和你论文中的 TF-IDF、Stat、Time、Sentiment 组合形成方法层面的呼应。

## 基本信息

- 标题：Effective and Effortless Features for Popularity Prediction in Microblogging Network
- 作者：Shuai Gao, Jun Ma, Zhumin Chen
- 年份：2014
- 类型：会议论文
- 来源：Proceedings of the 23rd International Conference on World Wide Web Companion
- DOI：10.1145/2567948.2577312
- PDF 文件：`effective_effortless_features_popularity_prediction_microblogging_2014.pdf`
- 元数据依据：Crossref DOI 元数据
- 内容依据：官方 PDF 首页摘要与问题定义部分
- 说明依据：官方 PDF 摘要 + Crossref 元数据（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

该文与本论文都关心“在信息有限的情况下做热度预测”。不同的是，它更强调早期转发时间序列特征的低成本与高效性，而你的论文进一步展示了在不依赖早期转发行为时，文本内容与结构特征本身也可以成为稳定信号。

## 主要内容摘要

作者以新浪微博为例，把热度预测表述为二分类任务，研究在只观察帖子及其前若干次转发的前提下，哪些特征既有效又容易获取。论文比较了转发链时间特征和用户网络结构特征，发现仅使用前 10 次转发产生的时间特征就能取得较好的预测表现。其贡献在于强调特征可得性与预测性能的平衡，对你的论文讨论“为何选择直接从文本侧构造可解释特征”很有参考价值。
