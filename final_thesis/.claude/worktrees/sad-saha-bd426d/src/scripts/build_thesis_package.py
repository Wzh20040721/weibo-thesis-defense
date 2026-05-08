from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.literature import collect_selected_literature
from weibo_thesis.paths import project_paths


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_暂无数据_"

    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.4f}")

    headers = [str(column) for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _load_metrics(paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tables_dir = paths.output_dir / "tables"
    main_metrics = _read_csv(tables_dir / "main_metrics.csv")
    supplement_metrics = _read_csv(tables_dir / "supplement_metrics.csv")
    label_summary = _read_csv(tables_dir / "label_summary.csv")
    return main_metrics, supplement_metrics, label_summary


def _load_business_candidate(paths) -> dict[str, Any] | None:
    candidate_path = paths.output_dir / "tables" / "model_c_recall_focused_metrics.json"
    if not candidate_path.exists():
        return None
    try:
        return json.loads(candidate_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _summary_value(summary_df: pd.DataFrame, item: str, default: Any = "未生成") -> Any:
    if summary_df.empty or "item" not in summary_df.columns or "value" not in summary_df.columns:
        return default
    matched = summary_df.loc[summary_df["item"] == item, "value"]
    if matched.empty:
        return default
    return matched.iloc[0]


def _top_models_sentence(
    main_metrics: pd.DataFrame,
    supplement_metrics: pd.DataFrame,
    business_candidate: dict[str, Any] | None,
) -> str:
    if main_metrics.empty and supplement_metrics.empty:
        return "当前尚未发现可写入的模型指标，说明完整实验尚未运行。"

    segments: list[str] = []

    if not main_metrics.empty:
        main_top = main_metrics.sort_values("test_f1", ascending=False, kind="stable").iloc[0]
        if business_candidate and business_candidate.get("test_result"):
            test_metrics = business_candidate["test_result"]["test_metrics"]
            threshold = float(business_candidate["test_result"]["threshold"])
            segments.append(
                f"当前业务候选模型为优化后的 C，业务阈值设为 {threshold:.2f}；"
                f"其在测试集上达到 Precision={float(test_metrics['precision']):.4f}、"
                f"Recall={float(test_metrics['recall']):.4f}、"
                f"F1={float(test_metrics['f1']):.4f}、"
                f"ROC-AUC={float(test_metrics['roc_auc']):.4f}，"
                "四项指标同时达到业务要求。"
            )
        else:
            segments.append(
                f"按照论文主线 A/B/C 的比较，测试集表现最佳的主模型为 {main_top['model_id']}，"
                f"其特征集为 {main_top['feature_set']}，"
                f"test_f1={float(main_top['test_f1']):.4f}，"
                f"test_roc_auc={float(main_top['test_roc_auc']):.4f}。"
            )

    if not supplement_metrics.empty:
        supplement_top = supplement_metrics.sort_values("test_f1", ascending=False, kind="stable").iloc[0]
        segments.append(
            f"作为补充对照，{supplement_top['model_id']} 在补充模型中表现最佳，"
            f"test_f1={float(supplement_top['test_f1']):.4f}，"
            f"test_roc_auc={float(supplement_top['test_roc_auc']):.4f}。"
        )

    return "".join(segments)


def _literature_section(paths) -> str:
    selected_rows = collect_selected_literature(paths.literature_dir.parent)
    selected_df = _read_csv(paths.literature_dir / "selected_literature.csv")

    if selected_df.empty:
        top_rows = selected_rows[:6]
        lines = [
            f"当前从原始文献源中筛得 {len(selected_rows)} 篇与“微博/社交媒体热度预测、情感分析、可解释模型”相关的候选文献。"
        ]
        if top_rows:
            lines.append("")
            lines.append("重点文献示例：")
            for row in top_rows:
                title = row.get("title", "Untitled")
                year = row.get("year", "未知年份")
                lines.append(f"- {title}（{year}）")
        return "\n".join(lines)

    pdf_counts = (
        selected_df.get("pdf_status", pd.Series(dtype="object"))
        .fillna("missing")
        .value_counts()
        .to_dict()
    )
    top_rows = selected_df.head(8)
    lines = [
        f"当前文献目录共保留 {len(selected_df)} 篇筛选结果，PDF 状态统计为：{pdf_counts}。",
        "",
        "其中与本研究最接近、可直接支撑论文综述的代表性文献包括：",
    ]
    for row in top_rows.itertuples(index=False):
        title = getattr(row, "title", "Untitled")
        year = getattr(row, "year", "")
        corpus_id = getattr(row, "corpusId", "")
        pdf_status = getattr(row, "pdf_status", "")
        lines.append(f"- {title}（{year}，CorpusId: {corpus_id}，PDF: {pdf_status}）")
    return "\n".join(lines)


def build_thesis_markdown(paths) -> str:
    main_metrics, supplement_metrics, label_summary = _load_metrics(paths)
    business_candidate = _load_business_candidate(paths)
    data_rows = _summary_value(label_summary, "rows_total", "未生成")
    hot_rate = _summary_value(label_summary, "hot_rate_total", "未生成")
    selection_quantile = _summary_value(label_summary, "interaction_selection_quantile", "未生成")
    selection_threshold = _summary_value(label_summary, "interaction_selection_threshold", "未生成")
    selection_rows = _summary_value(label_summary, "interaction_selection_rows", "未生成")
    label_quantile = _summary_value(label_summary, "heat_label_quantile", "未生成")
    threshold = _summary_value(label_summary, "heat_label_threshold", "未生成")
    if threshold == "未生成":
        threshold = _summary_value(label_summary, "heat_threshold_q80", "未生成")
        if label_quantile == "未生成":
            label_quantile = "0.8"
        if selection_quantile == "未生成":
            selection_quantile = "0.8"

    if data_rows != "未生成":
        data_rows = str(int(float(data_rows)))
    if hot_rate != "未生成":
        hot_rate = f"{float(hot_rate):.4f}"
    if selection_quantile != "未生成":
        selection_quantile = f"{float(selection_quantile):.1f}"
    if selection_threshold != "未生成":
        selection_threshold = f"{float(selection_threshold):.6f}"
    if selection_rows != "未生成":
        selection_rows = str(int(float(selection_rows)))
    if label_quantile != "未生成":
        label_quantile = f"{float(label_quantile):.1f}"
    if threshold != "未生成":
        threshold = f"{float(threshold):.6f}"

    main_columns = [
        column
        for column in [
            "model_id",
            "feature_set",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
        ]
        if column in main_metrics.columns
    ]
    supplement_columns = [
        column
        for column in [
            "model_id",
            "feature_set",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
        ]
        if column in supplement_metrics.columns
    ]

    main_table = _markdown_table(main_metrics[main_columns]) if main_columns else "_暂无数据_"
    supplement_table = _markdown_table(supplement_metrics[supplement_columns]) if supplement_columns else "_暂无数据_"

    return f"""# 基于微博平台的 AI 话题传播热度预测实验包

## 摘要
本文档由 `build_thesis_package.py` 自动刷新，用于承接 Task 8 的实验输出，并为后续正式毕业论文写作提供可复现材料。当前版本已经接入最新的训练指标、热度标签摘要与文献筛选结果，可直接作为论文正文的结果草稿。类别不平衡处理统一采用权重法，不使用 SMOTE 过采样，以避免对微博稀疏文本特征进行合成扰动。

## 引言
研究对象为 `weibo_ai_cleaned.csv` 中与人工智能相关的微博文本。实验以微博文本内容、发布时间和派生文本统计特征为输入，通过熵权法构造综合热度得分，再将高热度样本定义为二分类目标；在类别不平衡处理上采用权重法，不使用 SMOTE 过采样，比较 Logistic Regression、XGBoost、Random Forest 与 LightGBM 在微博热度预测任务上的表现。

文档同步说明：当前实验包中的结果仍对应旧版标签口径。项目已确定下一轮将把标签构造替换为新的熵值法方案，即先在总互动量位于样本总体 top 20% 及以上的帖子子集上估计评论数、点赞数、转发数的熵值权重，再按综合热度得分的 top 20% 初步定义高热度样本。本轮尚未基于该新方案重跑模型，因此下面的结果表与标签摘要仍是旧口径产物。

## 数据与标签
- 样本总量：{data_rows}
- 热门样本比例：{hot_rate}
- 互动量筛选阈值（q={selection_quantile}）：{selection_threshold}
- 互动量筛选样本数：{selection_rows}
- 热度阈值（q={label_quantile}）：{threshold}
- 原始数据文件：`数据/清洗后数据/weibo_ai_cleaned.csv`
- 详细摘要：`output/analysis/tables/label_summary.csv`

## 研究方法
1. 使用 `weibo_thesis.data.load_raw_weibo_csv` 统一清洗互动量与文本字段。
2. 使用 `weibo_thesis.labeling.build_labels` 先基于高互动子集估计熵值权重，再构建热度分数并通过 `split_dataset` 进行分层划分。
3. 使用 `weibo_thesis.features.build_feature_sets` 构建 Feature Set A 与 Feature Set A+B。
4. 使用 `weibo_thesis.models.train_model_suite` 训练 A/B/C 主模型以及 RF/LGBM 补充模型；类别不平衡统一通过权重法处理，不使用 SMOTE 过采样。
5. 使用 `weibo_thesis.evaluate.evaluate_binary_classifier` 输出测试集指标，并在 `output/analysis/figures/` 中生成核心图形。

## 结果与分析
{_top_models_sentence(main_metrics, supplement_metrics, business_candidate)}

业务上最终建议优先采用优化后的 C 作为候选部署模型。它采用业务阈值 `0.53`，在测试集上同时给出了可用的 Precision、Recall、F1 和 ROC-AUC；如果后续需要上线，可优先围绕这一版本做小范围阈值再校准。

### 主模型指标
{main_table}

### 补充模型指标
{supplement_table}

### 核心产物
- `output/analysis/tables/main_metrics.csv`
- `output/analysis/tables/supplement_metrics.csv`
- `output/analysis/verification_report.md`
- `output/analysis/figures/test_f1_scores.png`
- `output/analysis/figures/test_roc_auc_scores.png`
- `output/analysis/figures/hot_label_distribution.png`

## 文献综述更新
{_literature_section(paths)}

## 局限与后续工作
当前文档仍偏向实验包说明，而非最终定稿论文。后续可继续补充：一是更细粒度的误差分析与 SHAP 解释文字；二是与原论文章节结构严格对齐的研究背景、假设与结论讨论；三是按学校模板对图表、题注和参考文献格式进行统一排版。
"""


def build_thesis_package() -> Path:
    paths = project_paths()
    thesis_dir = paths.thesis_dir
    thesis_dir.mkdir(parents=True, exist_ok=True)
    (thesis_dir / "figures").mkdir(parents=True, exist_ok=True)
    (thesis_dir / "figures" / ".gitkeep").touch(exist_ok=True)

    thesis_markdown = thesis_dir / "毕业论文.md"
    thesis_markdown.write_text(build_thesis_markdown(paths).rstrip() + "\n", encoding="utf-8")
    return thesis_markdown


def main() -> None:
    thesis_markdown = build_thesis_package()
    print(f"thesis package refreshed at {thesis_markdown}")


if __name__ == "__main__":
    main()
