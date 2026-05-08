# 第5章补充资产包（自动生成）

## 数据与口径
- 数据源：`C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\数据\清洗后数据\weibo_ai_cleaned.csv`
- 标签/切分：`weibo_thesis.labeling.build_labels(selection_quantile=0.8, label_quantile=0.8)` + `split_dataset(test_size=0.2, random_state=42)`
- 特征逻辑：`weibo_thesis.features.build_feature_sets(..., build_d=True)`
- 模型逻辑：`weibo_thesis.models.train_model_suite`（仅补充分析，不覆盖主线 A-H 主结果文件）

## 生成表格
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_01_model_config_summary.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_02_ablation_metrics.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_03_ablation_delta_summary.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_04_local_shap_case_examples.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_05_top_errors_summary.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_06_threshold_sensitivity.csv`

## 生成图片
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_01_ablation_f1.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_02_ablation_roc_auc.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_03_ablation_pr_auc.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_04_threshold_sensitivity_model_c.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_05_threshold_sensitivity_model_d.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_06_shap_waterfall_case_01.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_07_shap_waterfall_case_02.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_08_shap_waterfall_case_03.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\figures\chapter5_fig_09_shap_waterfall_case_04.png`

## 写作优先引用文件
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_02_ablation_metrics.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_03_ablation_delta_summary.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_04_local_shap_case_examples.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_05_top_errors_summary.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\tables\chapter5_06_threshold_sensitivity.csv`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\chapter5_assets\chapter5_tables.xlsx`

- 脚本运行耗时：1911.87 秒
