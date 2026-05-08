# 毕业论文 TeX 全文修订计划

**Goal:** 以 `D:\LearningResources\毕业论文\thesis\毕业论文.tex` 为唯一正式源稿，按新样本、新标签、新 A-F 模型体系重写论文，并在 `D:\LearningResources\毕业论文\final_thesis` 输出可编译 PDF、修订版 TeX、过程文件和图表副本。

**Architecture:** 保留当前 `.tex` 的六章结构，不再处理 LyX 文件。先生成必要统计表图与图表副本，再由多个 subagent 分章改写，最后统一术语、交叉引用、图表路径和 PDF 编译问题。

**Tech Stack:** LaTeX/XeLaTeX、Biber、Python 数据统计脚本、现有 `experiments/results/final_model_A-F` 结果、academic-writing 学术写作规范。

---

## Summary

- 正式源稿只使用 `thesis/毕业论文.tex`，完全忽略 `thesis/chapters/毕业论文.lyx`。
- 输出目录统一为 `D:\LearningResources\毕业论文\final_thesis`。
- 全文口径改为：
  - 样本：发帖数大于 50 且黄 V 认证的个人用户 AI 话题微博。
  - 标签：熵权法综合热度前 50% 的“高关注/更多关注”帖子。
  - 特征：5000 维 TF-IDF、LDA-Topic、Stat、Time、Sentiment。
  - 模型：只保留 A-F，删除 CatBoost、Stacking、旧 G/H 主线。
  - 不再把 SVD 和时间交互项写作正式使用特征。
- 最终模型叙事：
  - C 作为主线解释模型。
  - F 作为最终 F1/Recall 最优模型。
  - D 强调 ROC-AUC 与 Top5% Precision 优势。
  - E 强调 PR-AUC 优势。

## Key Changes

### 1. 输出目录与过程文件

执行阶段先创建：

- `final_thesis/毕业论文_final.tex`
- `final_thesis/毕业论文_final.pdf`
- `final_thesis/process/修改说明.md`
- `final_thesis/process/图表来源清单.md`
- `final_thesis/process/模型结果汇总表.csv`
- `final_thesis/figures/`

将以下来源文件复制或整理到 `final_thesis/process/`：

- `thesis/原始论文改动位置判断.md`
- `experiments/results/final_models_results_summary.md`
- A-F 最新结果目录中的 `metrics/evaluation_metrics.csv`
- C/D/E 的 `data/shap_summary.csv`
- A-F 的 `configs/experiment_config.yaml` 和 `configs/label_info.yaml`

将论文会引用的图片复制到 `final_thesis/figures/`，并在 TeX 中改用相对路径 `figures/...`。

### 2. 章节修订策略

保持当前六章结构：

1. 绪论
2. 理论基础及文献综述
3. 数据构建与特征工程
4. AI话题微博文本特征分析
5. 实验设计与结果分析
6. 结论与展望

第 1 章重写摘要、研究背景、研究目的、技术路线和创新点：

- 将“高热度/爆款/前 20%”统一改为“高关注/更多关注/前 50%”。
- 删除 A-H、CatBoost、Stacking、PACK、SVD、时间交互主线。
- 明确“不将账号属性作为模型输入，但在样本构建阶段用发帖活跃度和黄 V 认证控制样本异质性”。

第 2 章小幅调整文献综述：

- 保留文本内容预测、TF-IDF、XGBoost、SHAP 相关综述。
- 删除或弱化“本文已构建 CatBoost、Stacking、PACK”等旧实验表述。
- 补充 LDA 主题建模作为传统可解释主题特征的合理性说明。

第 3 章重点重写：

- `3.1 数据来源与样本构建`：加入发帖数 > 50、黄 V 认证筛选流程，说明最终建模样本为 `yellow_v_posts.csv`。
- `3.2 热度标签构建`：保留熵权法公式，但标签阈值改为前 50%，任务解释改为高关注/低关注识别。
- `3.4 特征体系构建`：改为 5000 维 TF-IDF、LDA-Topic、Stat、Time、Sentiment 五类特征。
- 删除 SVD、SVD×时间、上午×周末、上午×节假日等正式特征描述。
- `3.5 特征组合方案`：写入 A-F 新模型定义表。

第 4 章重写为描述统计与样本合理性分析：

- `4.1 AI话题微博数据概况`：替换为筛选后样本概况和标签分布。
- `4.2 热度分布与互动行为特征分析`：加入 `ln(总互动量+1)`，比较不同认证类型和粉丝分组分布。
- `4.3 文本结构与领域特征分析`：使用筛选后黄 V 样本和前 50% 标签解释 Stat 特征。
- `4.4 情绪与时间特征分析`：只写实际使用的情绪特征：帖子情感指数、日度情感指数、月度平均情感指数。
- `4.5 特征与关注度的初步关系分析`：统一使用高关注/低关注组，不再写少数爆款样本。

第 5 章按新 A-F 叙事重排：

- `5.1 任务定义与实验设置`：写明黄 V 样本、前 50% 标签、8:2 划分、A-F 特征组。
- `5.2 基线模型与主线模型比较`：比较 A/B/C。
- `5.3 模型可解释性分析`：以 C 为主解释模型，使用 C 的 SHAP/feature importance 图，重点展示 `feature_importance_without_text.png`、`feature_importance_only_topic.png`、`feature_importance_with_tfidf_and_topic.png`。
- `5.4 情绪特征增强模型 D`：说明 D 的 ROC-AUC 最高、Top5% Precision 最高。
- `5.5 优化策略模型 E/F`：E 写 Hard Negative Mining 和 PR-AUC 最高；F 写 Two-Stage XGBoost，F1=0.7669、Recall=0.8885。
- `5.6 综合比较`：汇总 A-F 指标表。
- 删除 CatBoost、Stacking、旧 G/H、旧消融实验中 SVD 与时间交互相关内容。

第 6 章重写结论：

- 不再说“预测少数爆款内容”。
- 结论改为“在高活跃黄 V 个人用户样本中，文本内容、主题、结构和情绪特征能够识别相对更易获得关注的帖子”。
- 局限补充：黄 V 与高活跃用户筛选提高一致性，但限制外推到普通用户、蓝 V、媒体账号。
- 展望补充：后续可加入日度情绪方差、跨年份滚动验证、预训练语言模型和动态传播预测。

## Tables And Figures

执行阶段需要生成或整理以下论文表图：

- 表 3-1：样本筛选流程统计。
- 表 3-2：A-F 模型特征组合表。
- 表 4-1：筛选后样本与标签概况。
- 表 4-2：不同认证类型/粉丝分组的 `ln(总互动量+1)` 分布统计。
- 表 5-1：A-F 模型设置表。
- 表 5-2：A-F 模型性能汇总表，数值使用：

| 模型 | Precision | Recall | F1 | ROC-AUC | PR-AUC | Top5% | Top10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.7439 | 0.7439 | 0.7439 | 0.8138 | 0.7963 | 0.9133 | 0.9059 |
| B | 0.7355 | 0.7658 | 0.7503 | 0.8156 | 0.8003 | 0.9337 | 0.9059 |
| C | 0.7250 | 0.7958 | 0.7587 | 0.8252 | 0.8093 | 0.9286 | 0.9237 |
| D | 0.7421 | 0.7632 | 0.7525 | 0.8261 | 0.8098 | 0.9388 | 0.9186 |
| E | 0.7525 | 0.7138 | 0.7327 | 0.8257 | 0.8119 | 0.9337 | 0.9160 |
| F | 0.6745 | 0.8885 | 0.7669 | 0.8170 | 0.8009 | 0.9286 | 0.9135 |

优先引用现有图：

- `data/ln_dist_by_verified_type.png`
- `data/ln_dist_by_follower_tier.png`
- `data/ln_dist_boxplot_comparison.png`
- `data/yellow_v_ln_distribution.png`
- `experiments/results/final_model_C/20260427_141715/plots/feature_importance_without_text.png`
- `experiments/results/final_model_C/20260427_141715/plots/feature_importance_only_topic.png`
- `experiments/results/final_model_C/20260427_141715/plots/feature_importance_with_tfidf_and_topic.png`
- `experiments/results/final_model_D/20260427_141949/plots/roc_curve.png`
- `experiments/results/final_model_F/20260427_142511/plots/pr_curve.png`
- A-F 的 `confusion_matrix.png` 视篇幅择优使用。

若统计表缺少必要数值，执行阶段用 Python 从 `data/clean/yellow_v_posts.csv` 和实验输出文件生成 CSV/LaTeX 表，保存到 `final_thesis/process/`。

## Subagent Implementation Plan

确认后用 subagent 分工执行：

- Subagent 1：重写第 1-3 章，负责样本、标签、特征和模型定义口径统一。
- Subagent 2：重写第 4 章，负责描述统计、样本筛选合理性、图表说明。
- Subagent 3：重写第 5 章，负责 A-F 结果、SHAP、D/E/F 叙事和图表引用。
- Subagent 4：重写摘要、英文摘要、第 6 章、致谢前全文术语统一。
- 主 agent：整合所有章节、修复 LaTeX 编译、统一图表路径、检查引用和输出 PDF。

所有 subagent 必须遵守：

- 只修改 `final_thesis/毕业论文_final.tex` 或各自临时章节稿，不直接改原始 `thesis/毕业论文.tex`。
- 学术风格使用正式中文论文表达。
- 不写 SVD、时间交互、CatBoost、Stacking、模型 G/H 作为正式实验。
- 全文统一用“高关注/低关注”“获得更多关注”，少用“爆款”，不得继续写“前 20% 高热度”。
- 所有数字必须来自 `final_models_results_summary.md`、A-F `evaluation_metrics.csv`、`label_info.yaml` 或重新生成的过程表。

## Test Plan

- TeX 静态检查：
  - 搜索 `前20`、`前 20`、`20\%`、`CatBoost`、`Stacking`、`模型G`、`模型H`、`SVD`、`时间交互`，确认不作为正式实验残留。
  - 搜索 `高热度` 和 `爆款`，只允许在概念解释或必要过渡中出现，正文主口径改为“高关注”。
- 图表检查：
  - 确认 TeX 中所有 `\includegraphics` 路径都能在 `final_thesis/` 下找到。
  - 确认所有表格编号和正文引用一致。
- 编译验收：
  - 在 `final_thesis/` 下运行 `xelatex 毕业论文_final.tex`。
  - 运行 `biber 毕业论文_final`。
  - 再运行两次 `xelatex 毕业论文_final.tex`。
  - 必须生成 `final_thesis/毕业论文_final.pdf`。
- 内容验收：
  - 摘要、正文、结论中的样本量、标签比例、模型编号和最优模型结论一致。
  - 第 5 章结论明确：C 是主线解释模型，F 是 F1/Recall 最优预测模型，D 是 ROC-AUC/Top5% 优势模型，E 是 PR-AUC 优势模型。

## Assumptions

- 最终论文源文件以 `thesis/毕业论文.tex` 为准，完全不处理 LyX。
- `final_thesis` 中可以创建新文件、复制图表、生成过程 CSV/Markdown 和最终 PDF。
- 当前机器已存在 `xelatex`、`biber`、`latexmk`，因此 PDF 编译成功是硬性验收项。
- 如部分描述统计表缺少现成结果，执行阶段允许从现有数据重新生成，不改变原始数据文件。
