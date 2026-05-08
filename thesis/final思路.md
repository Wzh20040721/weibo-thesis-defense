## 数据部分
1. 原始数据筛选：
	1. 筛子1：选择观测发帖数大于50条的用户的帖子，这说明用户在2012-2024年期间持续关注人工智能的走势，说明发布者对于人工智能的了解程度足够高，而不只是随口一提的路人
	2. 筛子2：继续筛选`黄V`认证的用户，属于个人用户而不是机构和媒体，更符合任务目标
	
2. 原始数据：极端偏态分布 -》根据不同认证和粉丝数量查看帖子`ln(总互动量+1)`的分布情况 -》验证`黄V认证`的帖子分布最适合用来做模型训练，因为最接近正态分布 
3. 构建热度标签：使用目前的熵权法前50%作为“获得更多关注的帖子”。
4. 特征提取：
	1. tf-idf and svg 最终使用 5000维 tfidf
	2. sentiment 帖子情感指数、日度情感指数、月度平均情感指数、[日度方差,这个目前还没有]
	3. 统计特征组
	4. 时间组
5. 原始数据和各种特征的描述性统计
## 实验部分
走 A B C 
先交代任务然后讨论性能。然后到重点。
论文的重点不在模型的性能上面而是预测的可解释性，什么样的帖子容易火。也就是shap！
在进行特征重要性分析的时候，发现shap重要性【去除tfidf和lda主题建模】如下图所示：
![[feature_importance_without_text.png]]
基于ABC基础实验套组的结果，先进行特征的重要性分析，也就是shap的详细讨论。这应该是讨论完主线和基线模型性能之后应该立即做的事情。分别通过性能讨论引出实验EF，通过shap引出实验D。
发现情绪是相当重要的特征，进而引入实验D，增加了sentiment特征。
同时因为，结果中pr相对recall降低，补充了模型E和F。e，在实验c的基础上引入 Hard Negative Mining。F采用“两阶段 XGBoost”框架，先进行高召回候选筛选，再进行精细排序。

新的所有模型的配置文件及运行命令，分别对应如下：

| 模型名称 | 配置文件地址                                                                  | 配置运行命令                                                                                      |
| ---- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| A    | D:\LearningResources\毕业论文\configs\experiments\final_models\model_A.yaml | python src/scripts/run_experiment.py --config configs\experiments\final_models\model_A.yaml |
| B    | D:\LearningResources\毕业论文\configs\experiments\final_models\model_B.yaml | python src/scripts/run_experiment.py --config configs\experiments\final_models\modelB.yaml  |
| C    | D:\LearningResources\毕业论文\configs\experiments\final_models\model_C.yaml | python src/scripts/run_experiment.py --config configs\experiments\final_models\model_C.yaml |
| D    | D:\LearningResources\毕业论文\configs\experiments\final_models\model_D.yaml | python src/scripts/run_experiment.py --config configs\experiments\final_models\model_D.yaml |
| E    | D:\LearningResources\毕业论文\configs\experiments\final_models\model_E.yaml | python src/scripts/run_experiment.py --config configs\experiments\final_models\model_E.yaml |
| F    | D:\LearningResources\毕业论文\configs\experiments\final_models\model_F.yaml | python src/scripts/run_experiment.py --config configs\experiments\final_models\model_F.yaml |
