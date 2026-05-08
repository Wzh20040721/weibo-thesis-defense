# Final A-F 模型结果汇总

生成时间：2026-04-28

| 模型 | 特征/方法 | 结果目录 | Precision | Recall | F1 | ROC-AUC | PR-AUC | Top5% Precision | Top10% Precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | A | `experiments/results/final_model_A/20260428_195128` | 0.7393 | 0.7393 | 0.7393 | 0.8113 | 0.7902 | 0.8827 | 0.8880 |
| B | A_topic | `experiments/results/final_model_B/20260428_195220` | 0.7243 | 0.7678 | 0.7454 | 0.8124 | 0.7925 | 0.9082 | 0.8855 |
| C | AB_topic | `experiments/results/final_model_C/20260428_195444` | 0.7181 | 0.8055 | 0.7593 | 0.8215 | 0.8012 | 0.9133 | 0.9008 |
| D | AB_topic_sentiment | `experiments/results/final_model_D/20260428_195737` | 0.7361 | 0.7724 | 0.7538 | 0.8237 | 0.8043 | 0.9133 | 0.9008 |
| E | AB_topic | `experiments/results/final_model_E/20260428_200028` | 0.7526 | 0.7342 | 0.7433 | 0.8239 | 0.8057 | 0.9235 | 0.8931 |
| F | AB_topic | `experiments/results/final_model_F/20260428_200338` | 0.6768 | 0.8763 | 0.7637 | 0.8121 | 0.7935 | 0.9133 | 0.8880 |

说明：以上结果来自各 final_model_A-F 目录下最新时间戳实验的 `metrics/evaluation_metrics.csv`。F 为最高 F1 与 Recall 模型；E 为最高 Precision、ROC-AUC、PR-AUC 和 Top5% Precision 模型；C 作为主解释模型。
