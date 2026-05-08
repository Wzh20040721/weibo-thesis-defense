# 第4章数据资产包说明

## 数据与口径
- 清洗后主数据：`C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\数据\清洗后数据\weibo_ai_cleaned.csv`
- 标签构建：`weibo_thesis.labeling.build_labels(selection_quantile=0.8, label_quantile=0.8)`（当前正式20%方案）
- 特征构建：复用 `weibo_thesis.features.py` 当前逻辑（结构化特征、时间特征、情绪特征、TF-IDF查询词过滤）
- 不使用 feature cache；本脚本所有特征均实时构建

## 输出说明
- 表格目录：`C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter4_analysis\tables`（13份CSV）
- 图像目录：`C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter4_analysis\figures`（15张PNG）
- 汇总Excel：`C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter4_analysis\chapter4_tables.xlsx`

## 统计与检验方法
- 数值特征差异检验：Mann-Whitney U；效应量：Cliff's delta（若不可得则回退Cohen's d）
- 二元特征差异检验：Chi-square；效应量主报 risk difference，并附 Cramér's V
- 相关性：Spearman（分别对应 `heat_score` 与 `is_hot`）

## 绘图说明
- `chapter4_fig_05/06/07` 为处理强偏态分布，仅绘图时使用 `log1p`；统计表仍基于原始数值
- 其余图未做 winsorize/clipping 进入统计结果

## 第4章可直接引用的小节对应
- 4.1 数据概况与标签分布：表01-03，图01-04
- 4.2 热度与互动行为描述：表04，图05-07
- 4.3 文本结构与领域特征：表05-06、11，图08-10、13-14
- 4.4 情绪与时间特征：表07-08，图11-12
- 4.5 特征与热度初步关系：表09-10、12，图15
- 4.6 案例补充（可选）：表13
