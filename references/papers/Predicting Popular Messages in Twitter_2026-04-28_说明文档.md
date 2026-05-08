# Predicting Popular Messages in Twitter

## 下载原因

这篇论文是社交媒体热度预测领域的早期代表作，直接研究 Twitter 消息未来转发量预测，适合支撑文献综述中“早期研究侧重发布时间、用户影响力、消息内容与扩散特征”的论述。

## 基本信息

- 标题：Predicting Popular Messages in Twitter
- 作者：Liangjie Hong, Ovidiu Dan, Brian D. Davison
- 年份：2011
- 类型：会议论文
- 来源：Proceedings of the 20th International Conference Companion on World Wide Web
- DOI：10.1145/1963192.1963222
- PDF 文件：`predicting_popular_messages_twitter_2011.pdf`
- 元数据依据：Crossref DOI 元数据
- 内容依据：PDF 首页摘要与正文导论
- 说明依据：官方 PDF 首页摘要 + Crossref 元数据（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

这篇文章可以用于支撑“社交媒体关注度预测已形成较早研究传统”的背景，也可作为对照说明：早期工作常同时引入内容、时间、用户元数据和社交图结构，而你的论文则有意识地收缩到文本内容及其直接派生特征。

## 主要内容摘要

论文将消息热度预测表述为分类问题，分别判断消息是否会被转发、以及未来转发量所处区间。作者综合考察了消息内容、时间信息、消息与用户元数据以及用户社交图结构等多类特征，并在大规模 Twitter 数据集上验证了这些特征对未来转发预测的有效性。其核心价值在于明确提出了“可在帖子传播早期甚至发布时预测热度”的研究范式。
