# ONE BY ONE 实验运行指南

> 本指南用于指引 实验分析师 使用已经构建好的代码和配置文件高效的进行实验，随后进行分析

1. 实验的运行顺序如下，注意模型顺序一定是【A - B - C - E - D - F - H】：
   1. tf-idf=1000 组：A B C E D F H&#x20;
      1. 对应文件夹：configs\experiments\one\_by\_one\1000
      2. 对应配置文件： model\_\*\_1000.yaml 【 “\*” 代表 A B C E D F H 中的一个】
   2. tf-idf=5000 组：A B C E D F H
      1. 对应文件夹：configs\experiments\one\_by\_one\5000
      2. 对应配置文件： model\_\*\_5000.yaml 【 “\*” 代表 A B C E D F H 中的一个】
   3. tf-idf=10000 组：A B C E D F H
      1. 对应文件夹：configs\experiments\one\_by\_one\10000
      2. 对应配置文件： model\_\*\_10000.yaml 【 “\*” 代表 A B C E D F H 中的一个】
   4. tf-idf 无限制组：A B C E D F H
      1. 对应文件夹：configs\experiments\one\_by\_one\none
      2. 对应配置文件： model\_\*\_NONE.yaml 【 “\*” 代表 A B C E D F H 中的一个】
2. 单独的模型训练说明：

   这里的 run\_experiment.py 是一个入口文件，已经测试过所有除了G模型的配置文件，都可以通过在终端运行下面的命令来进行。具体模型不同，用相应的配置文件地址。
   ```PowerShell
   cd d:/LearningResources/毕业论文
   python src/scripts/run_experiment.py --config configs/experiments/one_by_one/1000/model_H_1000.yaml
   ```
3. 主要诉求：我需要你，按照 A B C E D F H 的顺序，在不同tf\_idf规模上面跑这些模型。
   ```
   具体来说，先跑 1000 组 然后 5000， 10000 ,none。
   使用已经写好的配置文件，使用顺序如下：
   1. configs/experiments/one_by_one/1000/model_A_1000.yaml
   2. configs/experiments/one_by_one/1000/model_B_1000.yaml
   3. configs/experiments/one_by_one/1000/model_C_1000.yaml
   4. configs/experiments/one_by_one/1000/model_E_1000.yaml
   5. configs/experiments/one_by_one/1000/model_D_1000.yaml
   6. configs/experiments/one_by_one/1000/model_F_1000.yaml
   7. configs/experiments/one_by_one/1000/model_H_1000.yaml
   8. configs/experiments/one_by_one/1000/model_A_5000.yaml
   ...
   ```
4. 我不用你写代码把所有运行都放到一个大的命令文件中，你就一次运行一次的就行。
5. 注意1：一定不要跑模型G的配置文件
6. 注意2：在切换tf\_idf组的时候要把 D:\LearningResources\毕业论文\experiments\cache\tfidf\_default 删掉，也就是运行下面的代码：
   ```PowerShell
   Remove-Item -Recurse -Force "d:/LearningResources/毕业论文/experiments/cache"
   ```
7. 一定要使用本项目下的python环境

