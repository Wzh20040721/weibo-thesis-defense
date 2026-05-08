1. 本项目是毕业论文项目，论文核心是使用文本内容特征预测社交媒体帖子能否成为爆款。
2. 本项目的项目结构目前已经形成了承受的框架，当需要增加特征或者增加实验的时候，代码的撰写应该参照：[新增使用指南](RECONSTRUCTION_REPORT.md:497)
3. 当需要收集新的参考文献的时候，可以采用`paper-lookup`的skill，并将最终采用的文章下载到 `D:\LearningResources\毕业论文\references\papers` 中,并形成对应的bib文件,除此之外应该为每一篇下载的文章配上一个解释的md文档，命名为`文章标题_下载日期_说明文档.md`说明这篇文章的下载原因和主要内容和基本信息,撰写文档的时候使用 `bgpt-paper-search` 这个skill。
4. 写论文的时候，语言逻辑上应该采用专业的学术论文风格，格式上直接写lyx语法即可。论文文件都放在 `D:\LearningResources\毕业论文\thesis` 中。
5. 当我不清楚自己生成的文件应该放置在那里的时候，可以参考 `D:\LearningResources\毕业论文\RECONSTRUCTION_REPORT.md`。
6. 实验运行说明：
   - 运行单独模型实验（自动 标签生成+特征工程+训练模型+评估模型+生成图表+保存数据）：
     ```bash
     cd d:/LearningResources/毕业论文
     python src/scripts/run_experiment.py --config configs/experiments/model_A_1000.yaml
     ```
   - 生成多模型的汇总对比图：
     ```bash
     cd d:/LearningResources/毕业论文
     python src/scripts/run_summary.py
     ```
   - 实验结果保存在 `experiments/results/` 目录下，每次运行生成带时间戳的子目录
   - 单个实验结果包含：configs、metrics、predictions、plots、data 等子目录
   - 汇总脚本会读取所有实验结果，生成对比图表保存在 `experiments/summary/` 目录

