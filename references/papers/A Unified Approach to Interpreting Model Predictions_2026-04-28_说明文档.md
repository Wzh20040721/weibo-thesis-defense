# A Unified Approach to Interpreting Model Predictions

## 下载原因

如果论文后续要讨论特征重要性与局部解释，这篇 SHAP 方法论文就是核心来源文献，应当与 XGBoost 一起成套补齐。

## 基本信息

- 标题：A Unified Approach to Interpreting Model Predictions
- 作者：Scott M. Lundberg, Su-In Lee
- 年份：2017
- 类型：会议论文
- 来源：Advances in Neural Information Processing Systems 30
- URL：https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
- PDF 文件：`unified_approach_interpreting_model_predictions_2017.pdf`
- 元数据依据：NeurIPS 官方页面、DBLP
- 内容依据：官方 PDF 首页摘要
- 说明依据：NeurIPS 官方 PDF 摘要 + DBLP 元数据（BGPT 未返回该文可用结构化结果）

## 与本论文的关联

你的论文强调“预测性能之外还要解释什么样的内容更容易获得关注”，因此 SHAP 是连接模型输出与可解释结论的关键方法文献。它尤其适合支撑后续对文本统计、时间、情感等可解释变量的贡献分析。

## 主要内容摘要

论文提出统一的模型预测解释框架 SHAP，把单个特征对单次预测的贡献表示为加性特征归因值，并证明在一类满足特定性质的解释方法中，Shapley 值形式具有唯一性。作者同时展示了该框架如何统一多种既有解释方法，并在计算效率与一致性上取得改进。对于你的研究，这篇论文的重要性在于为“为什么可以用 SHAP 解释 XGBoost 决策”提供理论依据。
