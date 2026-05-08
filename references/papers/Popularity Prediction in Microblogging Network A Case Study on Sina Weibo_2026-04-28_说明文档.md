# Popularity Prediction in Microblogging Network A Case Study on Sina Weibo

## 下载原因

这篇论文直接以新浪微博为研究对象，和你的数据场景最接近，是本轮补充里最值得优先纳入综述的中文社交媒体传播预测文献之一。

## 基本信息

- 标题：Popularity Prediction in Microblogging Network: A Case Study on Sina Weibo
- 作者：Peng Bao, Hua-Wei Shen, Junming Huang, Xue-Qi Cheng
- 年份：2013
- 类型：会议论文
- 来源：Proceedings of the 22nd International Conference on World Wide Web
- DOI：10.1145/2487788.2487877
- PDF 文件：`popularity_prediction_microblogging_network_sina_weibo_2013.pdf`
- 元数据依据：Crossref DOI 元数据
- 内容依据：arXiv PDF 首页摘要与问题定义部分
- 说明依据：arXiv 摘要 + Crossref 元数据（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

这篇文章与本论文同属微博场景，但侧重点在扩散网络结构。它非常适合用于形成对照：已有微博热度预测研究通常会引入早期扩散结构特征，而你的论文选择通过样本控制后聚焦文本内容及其派生特征，从而突出内容本身的解释力。

## 主要内容摘要

论文研究微博热度预测时，将注意力放在早期转发用户形成的传播网络结构上，重点分析 link density 和 diffusion depth 等指标与最终热度之间的关系。作者在新浪微博数据上发现，早期采用者的结构多样性能够显著改进长期热度预测，说明传播网络的结构特征能够为流行度判断提供重要线索。这一结果也从反面强化了你的研究价值：即使不使用网络结构，也值得单独考察文本内容还能解释多少热度差异。
