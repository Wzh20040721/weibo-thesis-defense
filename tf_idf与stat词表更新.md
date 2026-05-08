```md
你现在接手一个毕业论文项目，路径为：

D:\LearningResources\毕业论文

项目主题：使用微博 AI 话题帖子的文本内容特征，预测帖子是否会成为“高关注”帖子。

## 总体目标

请完成以下完整闭环：

1. 修改代码：
   - 加强 TF-IDF token 过滤。
   - 扩展 Stat 特征中的 AI 术语词表和情绪提示词表。
2. 删除 TF-IDF cache。
3. 重新跑 final A-F 实验。
4. 重新跑模型 C 真实消融实验。
5. 重新生成模型 C 可解释性图表。
6. 更新论文 Markdown。
7. 根据更新后的 Markdown 同步修改 TeX。
8. 在 `final_thesis` 中完成 PDF 编译。

最终必须产出：

- `D:\LearningResources\毕业论文\final_thesis\毕业论文_final.md`
- `D:\LearningResources\毕业论文\final_thesis\毕业论文_final.tex`
- `D:\LearningResources\毕业论文\final_thesis\毕业论文_final.pdf`
- `D:\LearningResources\毕业论文\final_thesis\figures\` 中的最新图表
- `D:\LearningResources\毕业论文\final_thesis\process\` 中的过程文件

不要处理 LyX。

## 当前正式论文文件

Markdown 当前主稿：

`D:\LearningResources\毕业论文\final_thesis\毕业论文_final.md`

TeX 最终稿应输出到：

`D:\LearningResources\毕业论文\final_thesis\毕业论文_final.tex`

PDF 最终稿应输出到：

`D:\LearningResources\毕业论文\final_thesis\毕业论文_final.pdf`

可以参考原始 TeX：

`D:\LearningResources\毕业论文\thesis\毕业论文.tex`

但不要直接覆盖它。所有最终文件放在 `final_thesis`。

## 论文正式口径

必须保持：

- 样本：发帖数 > 50 且黄 V 认证的个人用户 AI 话题微博。
- 标签：熵权法 heat_score 前 50% 为高关注。
- 特征组：TF-IDF、LDA-Topic、Stat、Time、Sentiment。
- 模型：只保留 A-F。
- 主解释模型：C。
- 最终性能模型通常为 F，但重新跑实验后必须以新结果为准。
- 不写正式实验：SVD、时间交互项、CatBoost、Stacking、旧 G/H。
- AI 术语数量解释为“技术密度与阅读复杂性”，不是主题集中度。

## 任务 1：修改 TF-IDF token 过滤逻辑

请定位并修改 TF-IDF 特征构建代码，重点查看：

- `src/weibo_thesis/features/tfidf_features.py`
- `src/weibo_thesis/features/feature_sets.py`
- 其他被 `run_experiment.py` 调用到的 tokenizer、stopwords、token filter 代码

当前问题：
模型 C 的 `shap_summary.csv` 中出现了很多无意义 TF-IDF 词项，例如：

- `sh000001`
- 单独字母：`S`、`L`、`T`、`V`、`a`、`i` 等
- 带百分号的数字
- 带小数点的纯数字
- 其他无实际语义的股票代码、纯数字、纯符号 token

新增/强化过滤规则：

1. 过滤单个英文字母 token，例如：
   `a`、`i`、`s`、`l`、`t`、`v`、`S`、`L`、`T`、`V`
2. 过滤股票代码和指数代码，例如：
   `sh000001`、`sz000001`、`sh`/`sz` 开头后接数字的 token。
3. 过滤纯数字 token。
4. 过滤带小数点的纯数字，例如：
   `3.14`、`0.5`、`12.00`
5. 过滤带百分号的数字，例如：
   `5%`、`12.5%`、`100％`
6. 过滤纯标点、纯符号、长度过短且无语义的 token。
7. 保留有意义的 AI 英文整体词，例如 `AI`、`AIGC`、`GPT`、`LLM`。但如果 tokenizer 拆成单字母 `a`、`i`，拆分后的单字母应过滤。
8. 在代码注释中简短说明过滤规则目的：减少股票代码、纯数字和碎片化字符对 TF-IDF/SHAP 解释的污染。

不要启用 SVD，不要改变样本、标签阈值和模型体系。

## 任务 2：扩展 Stat 特征词表

请定位：

- `src/weibo_thesis/features/text_features.py`
- `src/weibo_thesis/features/stat_features.py`
- `src/weibo_thesis/features/feature_sets.py`
- 所有定义 `AI_TERMS`、`POSITIVE_HINTS`、`NEGATIVE_HINTS` 的位置

当前问题：
- `ai_term_count` 词表过少。
- `positive_hint_count`、`negative_hint_count` 词表过少。

请扩展词表，建议包含但不限于：

AI 术语：
- 人工智能、AI、AIGC、AGI、ChatGPT、GPT、GPT-4、GPT-5、DeepSeek、Claude、Gemini、Sora
- 大模型、语言模型、多模态、生成式、生成式AI、智能体、Agent、具身智能
- 机器学习、深度学习、神经网络、强化学习、监督学习、无监督学习
- 训练、推理、微调、蒸馏、预训练、提示词、Prompt、RAG、向量数据库
- 算法、算力、模型、参数、数据集、开源、闭源
- 机器人、自动驾驶、智能驾驶、无人驾驶、语音识别、图像识别、计算机视觉、自然语言处理、NLP

积极提示词：
- 突破、领先、创新、升级、提升、加速、赋能、重磅、发布、开源、落地
- 高效、优秀、强大、震撼、惊艳、利好、增长、机会、红利、爆发
- 成功、首个、首次、冠军、最佳、免费、好用、推荐

消极提示词：
- 风险、担忧、焦虑、失业、替代、冲击、监管、隐私、安全、泄露
- 造假、幻觉、错误、争议、下滑、亏损、裁员、泡沫、崩盘
- 封禁、诉讼、侵权、危机、危险、失败、警惕、质疑

注意：
- 根据项目已有中文分词和编码方式调整实现。
- 不要因为编码问题导致词表统计失效。
- `ai_term_count` 在论文中解释为“技术密度与阅读复杂性”。

## 任务 3：删除 TF-IDF cache

重新跑实验前必须删除 TF-IDF 相关 cache，避免旧词表继续生效。

先查找 cache 目录，例如：

- `experiments/cache/`
- `data/cache/`
- 配置中 `tfidf.cache_dir` 指向的位置
- 代码中 `cache_dir` 或 `cache_suffix` 使用的位置

只删除 TF-IDF 特征缓存，不要误删：

- 原始数据
- 清洗数据
- 已有实验结果
- 论文文件

删除前请在最终说明中记录删除了哪些路径。

## 任务 4：重新跑 final A-F 实验

运行：

``bash
cd D:/LearningResources/毕业论文
python src/scripts/run_experiment.py --config configs/experiments/final_models/model_A.yaml
python src/scripts/run_experiment.py --config configs/experiments/final_models/model_B.yaml
python src/scripts/run_experiment.py --config configs/experiments/final_models/model_C.yaml
python src/scripts/run_experiment.py --config configs/experiments/final_models/model_D.yaml
python src/scripts/run_experiment.py --config configs/experiments/final_models/model_E.yaml
python src/scripts/run_experiment.py --config configs/experiments/final_models/model_F.yaml
``

记录每个模型最新结果目录和：

`metrics/evaluation_metrics.csv`

重新汇总 A-F 结果，并更新：

- `experiments/results/final_models_results_summary.md`
- `final_thesis/process/模型结果汇总表.csv`
- 论文正文中的 A-F 表格和结论

## 任务 5：重新跑模型 C 真实消融实验

已有真实消融配置：

- `configs/experiments/ablations/model_C_no_tfidf.yaml`
- `configs/experiments/ablations/model_C_no_lda.yaml`
- `configs/experiments/ablations/model_C_no_stat.yaml`
- `configs/experiments/ablations/model_C_no_time.yaml`

运行：

``bash
python src/scripts/run_experiment.py --config configs/experiments/ablations/model_C_no_tfidf.yaml
python src/scripts/run_experiment.py --config configs/experiments/ablations/model_C_no_lda.yaml
python src/scripts/run_experiment.py --config configs/experiments/ablations/model_C_no_stat.yaml
python src/scripts/run_experiment.py --config configs/experiments/ablations/model_C_no_time.yaml
``

然后运行：

``bash
python scripts/summarize_true_ablation_results.py
``

更新：

- `final_thesis/process/ch5_true_ablation_results.csv`
- `final_thesis/process/ch5_true_ablation_delta.csv`
- `final_thesis/figures/ch5_ablation_f1.png`
- `final_thesis/figures/ch5_ablation_roc_auc.png`
- `final_thesis/figures/ch5_ablation_pr_auc.png`

消融实验必须保持“完整模型 C vs 移除单一特征组”的真实消融口径，不要写成 A-D 递进式消融。

## 任务 6：重新生成模型 C 可解释性图表

更新模型 C 相关 SHAP 和 feature importance 图：

- `final_thesis/figures/model_C_shap_summary_beeswarm.png`
- `final_thesis/figures/model_C_feature_importance.png`
- `final_thesis/figures/model_C_feature_importance_with_tfidf_and_topic.png`
- `final_thesis/figures/model_C_feature_importance_without_text.png`
- `final_thesis/figures/model_C_feature_importance_only_tfidf.png`
- `final_thesis/figures/model_C_feature_importance_only_topic.png`
- `final_thesis/figures/model_C_local_TP_high_attention_correct.png`
- `final_thesis/figures/model_C_local_FN_high_attention_missed.png`
- `final_thesis/figures/model_C_local_TN_low_attention_correct.png`
- `final_thesis/figures/model_C_local_FP_low_attention_overpredicted.png`

可参考已有脚本：

- `scripts/generate_ch5_missing_explainability_assets.py`
- `scripts/regenerate_model_c_without_text_importance.py`
- `scripts/generate_ch5_threshold_sensitivity_assets.py`
- `scripts/summarize_true_ablation_results.py`

注意：
- `model_C_shap_summary_beeswarm.png` 之前出现过灰色点问题，原因是传入 sparse matrix。脚本中应使用 `x_test.toarray()` 作为展示矩阵。
- `model_C_feature_importance_without_text.png` 之前出现过标签和值错位问题，原因是 `src/weibo_thesis/explain.py` 中 yticklabels 反转。不要恢复旧错误。

## 任务 7：更新 Markdown 正文

更新：

`D:\LearningResources\毕业论文\final_thesis\毕业论文_final.md`

必须更新：

1. 第三章特征工程部分：
   - 更新 TF-IDF 过滤规则说明。
   - 说明过滤股票代码、纯数字、百分号数字、小数数字、单字母和符号碎片。
   - 更新 AI 术语词表和情绪提示词表说明。
   - AI 术语数量解释为“技术密度与阅读复杂性”。

2. 第五章 A-F 模型性能表：
   - 使用重新跑出来的新结果。
   - 不要保留旧 A-F 数值。
   - 重新判断 C/D/E/F 的结论是否变化。

3. 第五章可解释性分析：
   - 更新 TF-IDF 词项解释。
   - 不能继续解释被过滤掉的旧噪声词。
   - 检查最新 `shap_summary.csv` 中是否仍有 `sh000001`、单字母、百分号数字、小数数字等无意义词项。
   - 更新 `feature_importance_only_tfidf.png` 的文字解释。
   - 更新 `feature_importance_without_text.png` 中 Stat 特征解释。
   - 如果 `ai_term_count`、`positive_hint_count`、`negative_hint_count` 贡献变化，同步更新正文解释。

4. 第五章消融实验：
   - 使用新的真实消融结果。
   - 保持移除式消融口径。
   - 根据新结果重写结论。

5. 第六章结论：
   - 同步更新最终模型表现、重要特征、消融结论。
   - 摘要、第五章、第六章中的最优模型结论必须一致。

## 任务 8：同步更新 TeX

Markdown 更新完成后，根据 Markdown 内容生成或修改：

`D:\LearningResources\毕业论文\final_thesis\毕业论文_final.tex`

可以参考原始 TeX：

`D:\LearningResources\毕业论文\thesis\毕业论文.tex`

要求：

1. TeX 内容必须与 `毕业论文_final.md` 的最新结果一致。
2. 图表路径必须指向 `final_thesis/figures/` 下实际存在的图片。
3. A-F 性能表、消融实验表、可解释性图表说明必须使用最新结果。
4. 不要把旧模型、旧指标、SVD、时间交互项、CatBoost、Stacking、G/H 写回 TeX。
5. 保留学校论文格式需要的封面、摘要、目录、章节结构、参考文献设置等。若原始 TeX 中已有模板结构，应沿用模板结构，只替换正文内容和图表。
6. 如果 Markdown 到 TeX 自动转换不适配中文论文格式，可以手工整合，但最终必须能编译 PDF。

## 任务 9：PDF 编译

在：

`D:\LearningResources\毕业论文\final_thesis`

下编译：

``bash
xelatex 毕业论文_final.tex
biber 毕业论文_final
xelatex 毕业论文_final.tex
xelatex 毕业论文_final.tex
``

如果没有参考文献或 biber 配置不适用，可说明原因，但必须至少用 XeLaTeX 编译出 PDF。

最终必须生成：

`D:\LearningResources\毕业论文\final_thesis\毕业论文_final.pdf`

编译失败时：
- 不要停在报错。
- 阅读 `.log` 文件定位错误。
- 修复 TeX 语法、图片路径、表格、中文编译问题。
- 迭代直到 PDF 生成。

## 验收标准

完成后必须检查：

1. 最新模型 C 的 `data/shap_summary.csv`：
   不应仍存在：
   - `sh000001`
   - 单字母 token
   - 纯数字
   - 小数数字
   - 百分号数字

2. Markdown 和 TeX 中不应出现正式实验残留：
   - `CatBoost`
   - `Stacking`
   - `模型G`
   - `模型H`
   - `SVD`
   - `时间交互`
   - 旧指标如 `0.4242`、`0.7131`、`347,990`

3. 图片路径：
   - Markdown 中所有 `figures/xxx.png` 存在。
   - TeX 中所有 `\includegraphics` 路径存在。
   - PDF 中图表能正常显示。

4. 结果一致性：
   - `final_thesis/毕业论文_final.md`
   - `final_thesis/毕业论文_final.tex`
   - `final_thesis/毕业论文_final.pdf`
   三者内容结果一致。
   - 摘要、第五章、第六章中的最优模型结论一致。
   - A-F 表格数值来自最新 final 实验。
   - 消融表格数值来自最新真实消融实验。
   - 可解释性文字和最新 SHAP/feature importance 图一致。

5. 输出或更新说明文档：

`D:\LearningResources\毕业论文\final_thesis\process\修改说明.md`

说明：
- 修改了哪些 TF-IDF 过滤规则。
- 扩展了哪些 AI/情绪词表。
- 删除了哪些 cache。
- 重新跑了哪些实验。
- 最新 A-F 结果目录。
- 最新消融结果目录。
- 更新了哪些论文图表。
- Markdown、TeX、PDF 是否全部生成成功。
```