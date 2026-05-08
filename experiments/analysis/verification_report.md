# Task 8 Verification Report

- Dataset shape: 434988 rows x 19 columns
- Interaction selection threshold (q=0.8): 8.000000 (87953 rows)
- Heat label threshold (q=0.8): 0.001011
- Runtime seconds: 1174.90
- Main metrics CSV: `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\tables\main_metrics.csv`
- Supplement metrics CSV: `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\tables\supplement_metrics.csv`
- Label summary CSV: `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\tables\label_summary.csv`
- Best main model: C (test_f1=0.4242, test_roc_auc=0.7131)

## Entropy Weights

- comment_num: 0.330237
- star_num: 0.295548
- retweet_num: 0.374215

## Test Metrics

```text
model_id feature_set  test_precision  test_recall  test_f1  test_roc_auc  test_pr_auc  test_precision_at_top5pct  test_precision_at_top10pct
       A           A        0.286258     0.647420 0.396987      0.668876     0.326521                   0.429655                    0.390460
       B           A        0.258454     0.748838 0.384278      0.652963     0.314110                   0.423908                    0.380575
       C         A+B        0.298882     0.730299 0.424169      0.713065     0.378833                   0.516322                    0.462644
       D           D        0.323518     0.663376 0.434928      0.720491     0.398724                   0.557701                    0.492529
       E         A+B        0.337008     0.591345 0.429336      0.713064     0.385577                   0.535402                    0.472184
       F        PACK        0.278711     0.683637 0.395984      0.668303     0.324830                   0.428966                    0.390920
       G        PACK        0.334203     0.639729 0.439044      0.721165     0.397723                   0.558851                    0.491954
       H        PACK        0.479523     0.272169 0.347247      0.721348     0.398442                   0.560230                    0.494023
```

## Figures

- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\hot_label_distribution.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\test_f1_scores.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\test_roc_auc_scores.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\test_f1_scores_extra_models.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\test_roc_auc_scores_extra_models.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\test_pr_auc_scores_extra_models.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\pr_curve_comparison.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\yearly_hot_rate.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\shap_top_features_model_c.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\shap_feature_group_importance.png`
- `C:\Users\27159\.codex\worktrees\b79c\workspace\wzh毕业论文\output\analysis\figures\shap_summary.png`
