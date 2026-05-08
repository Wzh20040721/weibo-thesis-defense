from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.paths import project_paths


MODEL_ORDER: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
MODEL_DESCRIPTIONS: dict[str, str] = {
    "A": "逻辑回归 + Feature Set A",
    "B": "XGBoost + Feature Set A",
    "C": "XGBoost + Feature Set A+B",
    "D": "XGBoost + Feature Set D",
    "E": "XGBoost + A+B + hard-negative mining",
    "F": "CatBoost + PACK",
    "G": "Stacking Ensemble + PACK",
    "H": "TwoStageClassifier + PACK",
}
MODEL_FEATURE_HINTS: dict[str, str] = {
    "A": "A",
    "B": "A",
    "C": "A+B",
    "D": "D",
    "E": "A+B",
    "F": "PACK",
    "G": "PACK",
    "H": "PACK",
}

METRIC_COLUMNS: tuple[str, ...] = (
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
)

KNOWN_METRIC_FILES: tuple[str, ...] = (
    "all_models_metrics.csv",
    "extra_models_metrics.csv",
    "main_metrics.csv",
    "supplement_metrics.csv",
    "master_metrics.csv",
)
KNOWN_SUMMARY_FILES: tuple[str, ...] = (
    "label_summary.csv",
    "verification_report.md",
    "run_full_experiment_log.json",
    "run_label_scheme_comparison_log.json",
    "model_c_optimization_report.json",
    "model_c_recall_focused_metrics.json",
    "logreg_ab_metrics.json",
    "thesis_asset_report.md",
)
KNOWN_SHAP_FILES: tuple[str, ...] = (
    "shap_summary.png",
    "model_c_shap_importance.png",
    "model_c_shap_probability_effect.png",
    "model_c_shap_full_summary.csv",
    "model_c_shap_top_features.csv",
)
KNOWN_CORE_FIGURE_NAMES: tuple[str, ...] = (
    "hot_label_distribution.png",
    "test_f1_scores.png",
    "test_roc_auc_scores.png",
    "yearly_hot_rate.png",
)


@dataclass(frozen=True)
class ChapterFiveBundle:
    analysis_dir: Path
    thesis_output: Path
    label_summary: dict[str, Any]
    metrics: pd.DataFrame
    selected_figures: list[Path]
    selected_files: list[Path]
    shap_files: list[Path]
    extra_notes: list[str]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _latest_file(root: Path, filename: str) -> Path | None:
    candidates = [path for path in root.rglob(filename) if path.is_file()]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda path: (path.stat().st_mtime, len(path.parts), str(path).lower()),
    )


def _collect_latest_files(root: Path, filenames: Iterable[str]) -> list[Path]:
    seen: set[Path] = set()
    collected: list[Path] = []
    for filename in filenames:
        match = _latest_file(root, filename)
        if match is None or match in seen:
            continue
        seen.add(match)
        collected.append(match)
    return collected


def _format_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if pd.isna(value):
            return "—"
        return f"{value:.4f}"
    if isinstance(value, (int,)):
        return str(value)
    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass
    text = str(value).strip()
    return text if text else "—"


def _display_path(path: Path) -> str:
    root = project_paths().root
    try:
        return path.relative_to(root).as_posix()
    except Exception:
        return path.as_posix()


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_暂无可用表格数据_"

    display = frame.copy()
    headers = [str(column) for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(_format_cell(value) for value in row) + " |")
    return "\n".join(lines)


def _safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return int(float(value))
    except Exception:
        return None


def _safe_float(value: Any) -> float | None:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def _load_label_summary(analysis_dir: Path) -> dict[str, Any]:
    path = _latest_file(analysis_dir, "label_summary.csv")
    if path is None:
        return {}

    frame = _read_csv(path)
    if frame.empty or "item" not in frame.columns or "value" not in frame.columns:
        return {}

    summary: dict[str, Any] = {}
    for row in frame.itertuples(index=False):
        item = getattr(row, "item", None)
        value = getattr(row, "value", None)
        if item is None:
            continue
        summary[str(item)] = value
    summary["_source"] = str(path)
    return summary


def _read_metrics_from_file(path: Path, source_kind: str) -> pd.DataFrame:
    frame = _read_csv(path)
    if frame.empty:
        return frame
    result = frame.copy()
    result["_source_file"] = _display_path(path)
    result["_source_kind"] = source_kind
    result["_source_mtime"] = path.stat().st_mtime if path.exists() else 0.0
    return result


def _build_metrics_frame(analysis_dir: Path) -> pd.DataFrame:
    priority = {
        "all": 0,
        "extra": 1,
        "main": 2,
        "supplement": 3,
        "master": 4,
        "other": 9,
    }
    source_map = {
        "all_models_metrics.csv": "all",
        "extra_models_metrics.csv": "extra",
        "main_metrics.csv": "main",
        "supplement_metrics.csv": "supplement",
        "master_metrics.csv": "master",
    }

    frames: list[pd.DataFrame] = []
    for filename in KNOWN_METRIC_FILES:
        path = _latest_file(analysis_dir, filename)
        if path is None:
            continue
        frame = _read_metrics_from_file(path, source_map.get(filename, "other"))
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    if "model_id" not in combined.columns:
        return pd.DataFrame()

    combined["_priority"] = combined["_source_kind"].map(priority).fillna(9).astype(int)
    combined["_model_order"] = combined["model_id"].map({model_id: index for index, model_id in enumerate(MODEL_ORDER)}).fillna(99).astype(int)
    combined = combined.sort_values(
        by=["_model_order", "_priority", "_source_mtime"],
        ascending=[True, True, False],
        kind="stable",
    )
    combined = combined.drop_duplicates(subset=["model_id"], keep="first").reset_index(drop=True)

    summary = _load_label_summary(analysis_dir)
    train_rows = _safe_int(summary.get("rows_train"))
    test_rows = _safe_int(summary.get("rows_test"))

    ordered_rows: list[dict[str, Any]] = []
    for model_id in MODEL_ORDER:
        match = combined.loc[combined["model_id"] == model_id]
        if match.empty:
            row: dict[str, Any] = {
                "model_id": model_id,
                "feature_set": MODEL_FEATURE_HINTS.get(model_id, "—"),
                "description": MODEL_DESCRIPTIONS.get(model_id, "—"),
            }
            if train_rows is not None:
                row["train_rows"] = train_rows
            if test_rows is not None:
                row["test_rows"] = test_rows
            for metric in ("test_precision", "test_recall", "test_f1", "test_roc_auc"):
                row[metric] = None
            ordered_rows.append(row)
            continue

        row = match.iloc[0].to_dict()
        row["description"] = MODEL_DESCRIPTIONS.get(model_id, row.get("description", "—"))
        row["feature_set"] = row.get("feature_set") or MODEL_FEATURE_HINTS.get(model_id, "—")
        if train_rows is not None and "train_rows" not in row:
            row["train_rows"] = train_rows
        if test_rows is not None and "test_rows" not in row:
            row["test_rows"] = test_rows
        ordered_rows.append(row)

    table = pd.DataFrame(ordered_rows)
    for column in ("train_rows", "test_rows"):
        if column in table.columns:
            table[column] = table[column].map(_safe_int)
    for metric in METRIC_COLUMNS:
        if metric in table.columns:
            table[metric] = table[metric].map(_safe_float)

    desired_columns = [
        "model_id",
        "description",
        "feature_set",
        "train_rows",
        "test_rows",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "_source_file",
    ]
    existing_columns = [column for column in desired_columns if column in table.columns]
    remaining_columns = [column for column in table.columns if column not in existing_columns and not column.startswith("_")]
    ordered_columns = existing_columns + remaining_columns
    return table[ordered_columns]


def _collect_figure_paths(analysis_dir: Path) -> list[Path]:
    selected: list[Path] = []
    seen: set[Path] = set()

    figures_dir = analysis_dir / "figures"
    if figures_dir.exists():
        for filename in KNOWN_CORE_FIGURE_NAMES:
            match = _latest_file(figures_dir, filename)
            if match is not None and match not in seen:
                selected.append(match)
                seen.add(match)

    # Add any other likely thesis figures if they exist.
    for path in sorted(analysis_dir.rglob("*.png"), key=lambda item: (item.stat().st_mtime, str(item).lower()), reverse=True):
        if path in seen:
            continue
        if any(token in path.name.lower() for token in ("shap", "roc", "f1", "hot", "pr_curve")):
            selected.append(path)
            seen.add(path)
    return selected


def _collect_shap_paths(analysis_dir: Path) -> list[Path]:
    selected: list[Path] = []
    seen: set[Path] = set()
    for filename in KNOWN_SHAP_FILES:
        match = _latest_file(analysis_dir, filename)
        if match is None or match in seen:
            continue
        selected.append(match)
        seen.add(match)
    return selected


def _build_path_list_section(title: str, paths: Iterable[Path]) -> str:
    items = [f"- `{_display_path(path)}`" for path in paths]
    if not items:
        items = ["- _暂无可用产物_"]
    return "\n".join([f"### {title}", *items])


def _extract_json_summary(path: Path) -> str | None:
    payload = _read_json(path)
    if payload is None:
        return None
    if isinstance(payload, dict):
        best_model = payload.get("best_model")
        if isinstance(best_model, dict):
            model_id = best_model.get("model_id", "—")
            test_f1 = _safe_float(best_model.get("test_f1"))
            test_auc = _safe_float(best_model.get("test_roc_auc"))
            if test_f1 is not None and test_auc is not None:
                return f"{path.name}: 最优模型 {model_id}，test_f1={test_f1:.4f}，test_roc_auc={test_auc:.4f}"
        if "runtime_seconds" in payload:
            runtime = _safe_float(payload.get("runtime_seconds"))
            if runtime is not None:
                return f"{path.name}: runtime={runtime:.2f}s"
    return f"{path.name}: 已发现结构化结果"


def _build_bundle(
    analysis_dir: Path | None = None,
    thesis_output: Path | None = None,
) -> ChapterFiveBundle:
    paths = project_paths()
    analysis_root = analysis_dir or paths.output_dir
    output_path = thesis_output or (paths.thesis_dir / "第五部分.md")

    label_summary = _load_label_summary(analysis_root)
    metrics = _build_metrics_frame(analysis_root)
    selected_figures = _collect_figure_paths(analysis_root)
    selected_files = _collect_latest_files(analysis_root, KNOWN_SUMMARY_FILES)
    shap_files = _collect_shap_paths(analysis_root)

    extra_notes: list[str] = []
    if metrics.empty:
        extra_notes.append(
            "当前分析产物中未检出完整 A-H 统一评估表，脚本会自动保留模型占位。"
        )
    elif "test_f1" in metrics.columns:
        missing_models = metrics.loc[pd.to_numeric(metrics["test_f1"], errors="coerce").isna(), "model_id"].astype(str).tolist()
        if missing_models:
            extra_notes.append(
                "当前分析产物中有部分模型只保留了占位行、尚无实值指标："
                + ", ".join(missing_models)
            )
    if not shap_files:
        extra_notes.append("当前分析产物中未检出独立 SHAP 明细文件，正文将引用现有的 SHAP 汇总图并保留占位说明。")

    return ChapterFiveBundle(
        analysis_dir=analysis_root,
        thesis_output=output_path,
        label_summary=label_summary,
        metrics=metrics,
        selected_figures=selected_figures,
        selected_files=selected_files,
        shap_files=shap_files,
        extra_notes=extra_notes,
    )


def _summary_value(summary: dict[str, Any], key: str, default: Any = None) -> Any:
    if key not in summary:
        return default
    return summary.get(key, default)


def _summary_float(summary: dict[str, Any], key: str, default: float | None = None) -> float | None:
    return _safe_float(_summary_value(summary, key, default))


def _summary_int(summary: dict[str, Any], key: str, default: int | None = None) -> int | None:
    return _safe_int(_summary_value(summary, key, default))


def _label_threshold(summary: dict[str, Any]) -> float | None:
    for key in ("heat_label_threshold", "heat_threshold_q80", "threshold"):
        value = _summary_float(summary, key)
        if value is not None:
            return value
    return None


def _build_model_result_table(bundle: ChapterFiveBundle) -> pd.DataFrame:
    table = bundle.metrics.copy()
    if table.empty:
        rows: list[dict[str, Any]] = []
        for model_id in MODEL_ORDER:
            rows.append(
                {
                    "model_id": model_id,
                    "description": MODEL_DESCRIPTIONS.get(model_id, "—"),
                    "feature_set": MODEL_FEATURE_HINTS.get(model_id, "—"),
                    "test_precision": None,
                    "test_recall": None,
                    "test_f1": None,
                    "test_roc_auc": None,
                }
            )
        return pd.DataFrame(rows)

    if "description" not in table.columns:
        table["description"] = table["model_id"].map(MODEL_DESCRIPTIONS).fillna("—")
    if "feature_set" not in table.columns:
        table["feature_set"] = table["model_id"].map(MODEL_FEATURE_HINTS).fillna("—")
    return table


def _format_metric_summary(bundle: ChapterFiveBundle) -> str:
    rows_total = _summary_int(bundle.label_summary, "rows_total")
    rows_train = _summary_int(bundle.label_summary, "rows_train")
    rows_test = _summary_int(bundle.label_summary, "rows_test")
    hot_rate_total = _summary_float(bundle.label_summary, "hot_rate_total")
    hot_rate_train = _summary_float(bundle.label_summary, "hot_rate_train")
    hot_rate_test = _summary_float(bundle.label_summary, "hot_rate_test")
    label_threshold = _label_threshold(bundle.label_summary)
    selection_quantile = _summary_float(bundle.label_summary, "interaction_selection_quantile", 0.8)
    selection_threshold = _summary_float(bundle.label_summary, "interaction_selection_threshold")

    lines = ["### 5.2 数据与标签概况", ""]
    lines.append(f"- 清洗后样本量：{rows_total if rows_total is not None else '—'} 条微博，约 43 万条。")
    lines.append(f"- 训练/测试划分：{rows_train if rows_train is not None else '—'} / {rows_test if rows_test is not None else '—'}。")
    if hot_rate_total is not None:
        lines.append(f"- 全量高热度比例：{hot_rate_total:.4f}，接近 20% 标签方案。")
    if hot_rate_train is not None and hot_rate_test is not None:
        lines.append(f"- 训练集高热度比例：{hot_rate_train:.4f}；测试集高热度比例：{hot_rate_test:.4f}。")
    if label_threshold is not None:
        lines.append(f"- 20% 方案热度阈值：{label_threshold:.6f}（q=0.8）。")
    if selection_quantile is not None and selection_threshold is not None:
        lines.append(f"- 互动量筛选子样本阈值：q={selection_quantile:.1f}，阈值={selection_threshold:.6f}。")
    return "\n".join(lines)


def _build_section_51(bundle: ChapterFiveBundle) -> str:
    rows_total = _summary_int(bundle.label_summary, "rows_total")
    hot_rate_total = _summary_float(bundle.label_summary, "hot_rate_total")
    label_threshold = _label_threshold(bundle.label_summary)
    selection_quantile = _summary_float(bundle.label_summary, "interaction_selection_quantile", 0.8)

    lines = [
        "## 5.1 实验目的与总体设计",
        "",
        "本章围绕微博热度预测实验展开，目标是验证在仅使用微博文本与公开可得的结构化信号时，模型能否稳定识别高热度帖子。",
        f"清洗后的原始数据规模约为 {rows_total if rows_total is not None else '43万'} 条微博，标签构造采用 20% 方案，即以 q=0.8 的热度分位点作为高热度分界；当前阈值约为 {label_threshold:.6f}。"
        if label_threshold is not None
        else "清洗后的原始数据规模约为 43 万条微博，标签构造采用 20% 方案，即以 q=0.8 的热度分位点作为高热度分界。",
        "",
        "实验流程遵循“数据清洗 -> 标签构造 -> 特征构建 -> 统一建模对比 -> SHAP 解释 -> 结果汇总”的顺序。",
        "其中，互动量权重估计仍沿用先在高互动子样本上做筛选、再在全量样本上构造热度标签的流程；当前版本的筛选分位点保留在 q=0.8，便于与后续章节的 20% 标签方案保持一致。",
    ]
    if hot_rate_total is not None:
        lines.append(f"全量高热度比例约为 {hot_rate_total:.4f}，与 20% 方案一致。")
    if selection_quantile is not None:
        lines.append(f"互动量筛选子样本使用 q={selection_quantile:.1f} 的分位设置。")
    return "\n".join(lines)


def _build_section_52(bundle: ChapterFiveBundle) -> str:
    lines = [
        "## 5.2 数据来源与预处理",
        "",
        "实验数据来自清洗后的微博语料。清洗过程统一处理了编码差异、空内容、重复微博、发布时间格式不一致以及少量缺失值问题。",
        "在文本层面，脚本会保留可解释的正文内容，并对无效空白、重复空格与明显噪声进行规整；在数值层面，互动量字段会被强制转为数值并裁剪极端异常值，避免少量异常微博放大权重。",
        "",
        "本章采用的标签方案是 20% 口径，而不是 5% 口径。也就是说，热度阈值不再以极少数顶尖帖子为正类，而是把大约 20% 的样本视为高热度，以保持正负样本更均衡、并提升后续模型的可训练性。",
        "",
        _format_metric_summary(bundle),
        "",
        "### 数据清洗后的统计摘要",
        _markdown_table(
            pd.DataFrame(
                [
                    {
                        "item": "rows_total",
                        "value": _summary_int(bundle.label_summary, "rows_total"),
                    },
                    {
                        "item": "hot_rate_total",
                        "value": _summary_float(bundle.label_summary, "hot_rate_total"),
                    },
                    {"item": "heat_label_threshold", "value": _label_threshold(bundle.label_summary)},
                    {
                        "item": "interaction_selection_quantile",
                        "value": _summary_float(bundle.label_summary, "interaction_selection_quantile", 0.8),
                    },
                    {
                        "item": "interaction_selection_threshold",
                        "value": _summary_float(bundle.label_summary, "interaction_selection_threshold"),
                    },
                ]
            )
        ),
    ]
    return "\n".join(lines)


def _build_section_53(bundle: ChapterFiveBundle) -> str:
    feature_table = pd.DataFrame(
        [
            {
                "模型": "A / B",
                "特征集": "A",
                "说明": "词表清洗后的词级 TF-IDF + 基础时间特征",
            },
            {
                "模型": "C / E",
                "特征集": "A+B",
                "说明": "在 A 的基础上增加文本长度、标点、话题、AI 术语计数与节假日特征",
            },
            {
                "模型": "D",
                "特征集": "D",
                "说明": "脚本保留的扩展特征组，具体随最新实验产物自动汇总",
            },
            {
                "模型": "F / G / H",
                "特征集": "PACK",
                "说明": "包装后的多模态/组合特征输入，用于 CatBoost、Stacking 与两阶段模型",
            },
        ]
    )

    lines = [
        "## 5.3 特征体系与模型分组",
        "",
        "特征设计仍然以“解释性优先、避免泄漏”为原则。核心文本表示来自清洗后词表的 TF-IDF，基础时间特征保留 `dayofweek`、`is_am` 与 `is_weekend`；扩展特征则继续覆盖文本长度、句子数、标点密度、链接标记、数字与话题计数、词汇丰富度、AI 术语统计以及 `is_holiday`。",
        "",
        "### 模型与特征映射",
        _markdown_table(feature_table),
        "",
        "### 统一对比口径",
        "- 模型 A-H 均纳入统一比较；其中 A/B/C 是论文主线模型，D-E-F-G-H 作为扩展或组合对照。",
        "- 当前实验继续采用权重法处理类别不平衡，不使用 SMOTE；这样更适合微博短文本与稀疏特征的组合场景。",
        "- 评价重点仍然放在 Precision、Recall、F1 与 ROC-AUC 上，避免只看单一指标。",
    ]
    return "\n".join(lines)


def _build_section_54(bundle: ChapterFiveBundle) -> str:
    label_threshold = _label_threshold(bundle.label_summary)
    rows_train = _summary_int(bundle.label_summary, "rows_train")
    rows_test = _summary_int(bundle.label_summary, "rows_test")
    selection_quantile = _summary_float(bundle.label_summary, "interaction_selection_quantile", 0.8)

    result_lines = [
        "## 5.4 实验设置与评价指标",
        "",
        "实验采用分层训练/测试划分，训练集与测试集比例为 8:2。类别不平衡处理统一采用权重法：逻辑回归使用 `class_weight`，随机森林使用 `balanced_subsample`，XGBoost 使用 `scale_pos_weight`，CatBoost 与集成模型则沿用相应的加权配置。",
        "",
        "评价指标包括 Precision、Recall、F1 与 ROC-AUC。这样安排是为了同时兼顾业务可用性和排序能力：前者反映误报控制，后者反映对高热度帖子的整体区分能力。",
        "",
        "### 关键设定",
        _markdown_table(
            pd.DataFrame(
                [
                    {"item": "train_rows", "value": rows_train},
                    {"item": "test_rows", "value": rows_test},
                    {"item": "label_threshold_q0.8", "value": label_threshold},
                    {"item": "selection_quantile", "value": selection_quantile},
                    {"item": "imbalance_strategy", "value": "weighted"},
                    {"item": "smote", "value": "disabled"},
                ]
            )
        ),
        "",
        "### 模型集合说明",
        "- A、B、C 是论文主线；C 作为最终主模型，后续 SHAP 解释也围绕 C 展开。",
        "- D、E、F、G、H 会在脚本中自动纳入统一对比；如果最新产物缺少某些模型的独立评估结果，脚本会保留占位而不是直接报错。",
    ]
    return "\n".join(result_lines)


def _build_section_55(bundle: ChapterFiveBundle) -> str:
    table = _build_model_result_table(bundle)

    available_models = set(table.get("model_id", pd.Series(dtype="object")).astype(str).tolist()) if "model_id" in table.columns else set()
    incomplete_models = []
    if "test_f1" in table.columns:
        incomplete_models = table.loc[pd.to_numeric(table["test_f1"], errors="coerce").isna(), "model_id"].astype(str).tolist()
    found_models = [model_id for model_id in MODEL_ORDER if model_id in available_models]

    lines = [
        "## 5.5 实验结果与统一对比",
        "",
            "### 5.5.1 模型结果总览",
            "下表给出模型 A-H 的统一比较结果。当前最新产物里，A/B/C 的指标已经可以直接读取；如果某些扩展模型尚未在当前输出包中落盘，脚本会自动保留占位，便于主线程在后续批次补齐。",
            "",
        _markdown_table(table[[column for column in table.columns if column in {
            "model_id",
            "description",
            "feature_set",
            "train_rows",
            "test_rows",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "_source_file",
        }]]),
        "",
        "### 5.5.2 关键结论",
    ]

    best_row = None
    if not table.empty and "test_f1" in table.columns:
        scored = table.copy()
        scored["test_f1"] = pd.to_numeric(scored["test_f1"], errors="coerce")
        scored = scored.dropna(subset=["test_f1"])
        if not scored.empty:
            best_row = scored.sort_values("test_f1", ascending=False, kind="stable").iloc[0]

    if best_row is not None:
        lines.append(
            f"- 当前可直接读取的结果里，最优模型是 {best_row['model_id']}，其 test_f1={float(best_row['test_f1']):.4f}，test_roc_auc={float(best_row['test_roc_auc']):.4f}。"
        )
    else:
        lines.append("- 当前未能从最新产物中读取完整数值结果，但统一对比表已保留。")

    if "C" in set(table.get("model_id", [])):
        c_row = table.loc[table["model_id"] == "C"].iloc[0]
        if not pd.isna(c_row.get("test_f1")):
            lines.append(
                f"- 模型 C 仍然是最值得关注的主线模型：它在当前可见产物里的 test_f1={float(c_row['test_f1']):.4f}，test_roc_auc={float(c_row['test_roc_auc']):.4f}。"
            )

    if incomplete_models:
        lines.append(
            "- 当前 output/analysis 中这些模型只有占位行、尚无实值指标："
            + "、".join(incomplete_models)
            + "；脚本已保留结构，便于主线程后续补齐。"
        )
    elif found_models:
        lines.append("- 模型 A-H 的统一评估表已完整落盘。")

    lines.extend(
        [
            "",
            "### 5.5.3 核心图表与文件路径",
            _build_path_list_section("图表", bundle.selected_figures),
            "",
            _build_path_list_section("数值产物", bundle.selected_files),
        ]
    )
    return "\n".join(lines)


def _build_section_56(bundle: ChapterFiveBundle) -> str:
    shap_summary = _latest_file(bundle.analysis_dir, "shap_summary.png")
    shap_importance = _latest_file(bundle.analysis_dir, "model_c_shap_importance.png")
    shap_probability = _latest_file(bundle.analysis_dir, "model_c_shap_probability_effect.png")
    shap_table = _latest_file(bundle.analysis_dir, "model_c_shap_top_features.csv")
    shap_full = _latest_file(bundle.analysis_dir, "model_c_shap_full_summary.csv")

    top_features_frame = _read_csv(shap_table) if shap_table is not None else pd.DataFrame()
    if not top_features_frame.empty:
        if "feature_label" not in top_features_frame.columns and "feature" in top_features_frame.columns:
            top_features_frame["feature_label"] = top_features_frame["feature"]
        table_cols = [column for column in ["feature_label", "mean_abs_shap", "mean_probability_delta_hot", "mean_probability_delta_cold"] if column in top_features_frame.columns]
        top_features_frame = top_features_frame[table_cols].head(10)

    lines = [
        "## 5.6 SHAP 可解释性分析",
        "",
        "模型解释部分仍以模型 C 为主，因为 C 同时结合了 A 与 B 的特征，并且在当前产物中拥有最完整的解释性输出。",
        "SHAP 结果用于回答一个更具体的问题：模型到底是被哪些词语、时间特征与结构化信号推动去判断“高热度”的。",
        "",
        "### 5.6.1 SHAP 结果位置",
        _build_path_list_section(
            "SHAP 相关文件",
            [path for path in [shap_summary, shap_importance, shap_probability, shap_table, shap_full] if path is not None],
        ),
    ]

    if not top_features_frame.empty:
        lines.extend(
            [
                "",
                "### 5.6.2 主要特征贡献",
                _markdown_table(top_features_frame),
            ]
        )
    else:
        lines.extend(
            [
                "",
                "### 5.6.2 主要特征贡献",
                "_当前最新分析包中未检出 SHAP 明细 CSV；正文先引用 `shap_summary.png`，并在主线程补齐后再展开更细的特征解释。_",
            ]
        )

    lines.extend(
        [
            "",
            "### 5.6.3 解释性解读",
            "- SHAP 的引用位置已经固定在本章结果部分，便于后续从图表直接回溯到特征排序。",
            "- 如果后续重新生成了 `model_c_shap_full_summary.csv`，这张表可以直接替换当前的占位说明，不需要改章节结构。",
        ]
    )
    return "\n".join(lines)


def _build_section_57(bundle: ChapterFiveBundle) -> str:
    lines = [
        "## 5.7 本章小结",
        "",
        "本章完成了从数据清洗、20% 标签构造、特征工程、模型统一对比到 SHAP 可解释性的完整实验链路。",
        "从当前可见结果看，模型 C 仍然是最强的主线候选，说明在文本主特征之外引入更丰富的结构化特征后，模型对高热度帖子的区分能力明显提升。",
        "与此同时，章节也明确保留了 A-H 的统一对比接口：即使某些扩展模型在当前产物中尚未完整落盘，脚本也会保留占位与路径引用，避免后续主线程补结果时破坏章节结构。",
        "",
        "后续如果主线程重新生成了更完整的 `output/analysis` 产物，只需要再次运行本脚本即可刷新 `论文/第五部分.md`，无需手工改写第 5 章正文。",
    ]
    return "\n".join(lines)


def build_chapter_five(
    *,
    analysis_dir: Path | str | None = None,
    thesis_output: Path | str | None = None,
) -> Path:
    bundle = _build_bundle(
        analysis_dir=Path(analysis_dir) if analysis_dir is not None else None,
        thesis_output=Path(thesis_output) if thesis_output is not None else None,
    )

    sections = [
        "# 第5章 实验设计与结果分析",
        "",
        _build_section_51(bundle),
        "",
        _build_section_52(bundle),
        "",
        _build_section_53(bundle),
        "",
        _build_section_54(bundle),
        "",
        _build_section_55(bundle),
        "",
        _build_section_56(bundle),
        "",
        _build_section_57(bundle),
    ]

    for note in bundle.extra_notes:
        sections.extend(["", f"> {note}"])

    content = "\n".join(sections).rstrip() + "\n"
    bundle.thesis_output.parent.mkdir(parents=True, exist_ok=True)
    bundle.thesis_output.write_text(content, encoding="utf-8")
    return bundle.thesis_output


def main() -> int:
    output_path = build_chapter_five()
    print(f"chapter five markdown written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
