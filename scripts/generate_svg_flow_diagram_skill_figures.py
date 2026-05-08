from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = Path(r"C:\Users\27159\.codex\skills\svg-flow-diagram-main")
RENDERER = SKILL_DIR / "scripts" / "render_flow_svg.py"
OUT_DIR = ROOT / "final_thesis" / "figures" / "svg_flow_diagrams"
SPEC_DIR = OUT_DIR / "specs"


def write_spec(name: str, spec: dict) -> Path:
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    path = SPEC_DIR / f"{name}.json"
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def render(name: str, spec: dict) -> None:
    if not RENDERER.exists():
        raise FileNotFoundError(f"Renderer not found: {RENDERER}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = write_spec(name, spec)
    svg_path = OUT_DIR / f"{name}.svg"
    drawio_path = OUT_DIR / f"{name}.drawio"
    cmd = [
        sys.executable,
        str(RENDERER),
        str(spec_path),
        str(svg_path),
        "--drawio-out",
        str(drawio_path),
    ]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)


def roadmap_spec() -> dict:
    return {
        "width": 1900,
        "height": 980,
        "title": "论文总技术路线图",
        "subtitle": "基于文本内容特征的微博高关注帖子预测研究",
        "direction": "lr",
        "layoutModel": "columns",
        "groups": [
            {"id": "main_flow", "title": "主流程", "x": 60, "y": 180, "w": 1740, "h": 240, "align": "row", "gap": 70}
        ],
        "nodes": [
            {"id": "raw", "label": "原始微博数据", "caption": "AI 话题相关帖子", "x": 80, "y": 250, "w": 200, "h": 86, "group": "main_flow", "role": "entry", "tone": "sky"},
            {"id": "screen", "label": "样本筛选", "caption": "发帖数 > 50；黄 V 个人认证", "x": 330, "y": 250, "w": 220, "h": 96, "group": "main_flow", "role": "core", "tone": "sky"},
            {"id": "label", "label": "关注度标签构建", "caption": "评论 / 点赞 / 转发 → 熵权热度", "x": 600, "y": 250, "w": 245, "h": 96, "group": "main_flow", "role": "core", "tone": "mint"},
            {"id": "feature", "label": "文本内容特征工程", "caption": "TF-IDF / LDA / Stat / Time / Sentiment", "x": 900, "y": 250, "w": 265, "h": 100, "group": "main_flow", "role": "core", "tone": "sky"},
            {"id": "model", "label": "A-F 递进模型实验", "caption": "Logistic Regression、XGBoost 与 Two-Stage", "x": 1220, "y": 250, "w": 260, "h": 100, "group": "main_flow", "role": "core", "tone": "amber"},
            {"id": "explain", "label": "模型解释与消融", "caption": "SHAP、局部样本、特征组消融", "x": 1530, "y": 250, "w": 250, "h": 100, "group": "main_flow", "role": "core", "tone": "mint"},
            {"id": "conclusion", "label": "研究结论", "caption": "总结高关注预测机制", "x": 1530, "y": 650, "w": 250, "h": 90, "role": "exit", "tone": "sand", "shape": "pill"},
            {"id": "sample_note", "label": "最终样本", "caption": "19640 条黄 V 微博帖子；183 个用户；2013-2025", "x": 325, "y": 550, "w": 310, "h": 96, "role": "support", "tone": "graphite"},
            {"id": "hot_note", "label": "二分类标签", "caption": "高关注 / 低关注；样本比例约 50%", "x": 600, "y": 550, "w": 270, "h": 90, "role": "support", "tone": "mint"},
            {"id": "feat_note", "label": "五类特征组", "caption": "词项、主题、结构、时间、情绪", "x": 930, "y": 550, "w": 280, "h": 90, "role": "support", "tone": "graphite"},
        ],
        "edges": [
            {"from": "raw", "to": "screen", "label": "筛选 AI 话题", "kind": "primary", "tone": "sky"},
            {"from": "screen", "to": "label", "label": "保留有效样本", "kind": "primary", "tone": "sky"},
            {"from": "label", "to": "feature", "label": "生成监督标签", "kind": "primary", "tone": "mint"},
            {"from": "feature", "to": "model", "label": "构建模型输入矩阵", "kind": "primary", "tone": "sky"},
            {"from": "model", "to": "explain", "label": "评估并解释", "kind": "primary", "tone": "amber"},
            {"from": "explain", "to": "conclusion", "label": "归纳机制", "kind": "primary", "tone": "mint"},
            {"from": "screen", "to": "sample_note", "label": "形成样本集", "kind": "secondary", "tone": "graphite"},
            {"from": "label", "to": "hot_note", "label": "按前 50% 划分", "kind": "secondary", "tone": "mint"},
            {"from": "feature", "to": "feat_note", "label": "并行提取", "kind": "secondary", "tone": "sky"},
        ],
    }


def sample_label_spec() -> dict:
    return {
        "width": 1800,
        "height": 1350,
        "title": "样本筛选与关注度标签构建流程图",
        "subtitle": "标签由评论数、点赞数、转发数的熵权综合热度得分生成",
        "direction": "lr",
        "layoutModel": "swimlanes",
        "groups": [
            {"id": "sample", "title": "样本筛选", "x": 70, "y": 170, "w": 620, "h": 780, "align": "column"},
            {"id": "labeling", "title": "标签生成", "x": 880, "y": 170, "w": 760, "h": 780, "align": "column"},
        ],
        "nodes": [
            {"id": "raw", "label": "原始 AI 话题微博数据", "x": 240, "y": 250, "w": 260, "h": 76, "group": "sample", "role": "entry", "tone": "sky"},
            {"id": "clean", "label": "数据清洗", "x": 240, "y": 370, "w": 260, "h": 76, "group": "sample", "role": "core", "tone": "sky"},
            {"id": "fields", "label": "保留关键字段", "caption": "正文、时间、互动、认证、发帖数", "x": 240, "y": 500, "w": 300, "h": 90, "group": "sample", "role": "core", "tone": "sky"},
            {"id": "active", "label": "用户发帖数 > 50", "x": 240, "y": 640, "w": 280, "h": 78, "group": "sample", "role": "decision", "tone": "amber", "shape": "diamond"},
            {"id": "verified", "label": "黄 V 个人认证筛选", "x": 240, "y": 780, "w": 300, "h": 80, "group": "sample", "role": "core", "tone": "mint"},
            {"id": "sample_out", "label": "最终分析样本", "caption": "19640 条帖子；183 个用户；2013-2025", "x": 650, "y": 850, "w": 330, "h": 90, "role": "support", "tone": "graphite"},
            {"id": "metrics", "label": "三类互动指标", "caption": "评论数 / 点赞数 / 转发数", "x": 1040, "y": 270, "w": 320, "h": 88, "group": "labeling", "role": "data", "tone": "sky"},
            {"id": "normalize", "label": "归一化或标准化处理", "x": 1040, "y": 420, "w": 320, "h": 76, "group": "labeling", "role": "core", "tone": "sky"},
            {"id": "entropy", "label": "熵权法计算权重", "x": 1040, "y": 560, "w": 320, "h": 76, "group": "labeling", "role": "core", "tone": "mint"},
            {"id": "score", "label": "熵权综合热度得分", "x": 1040, "y": 700, "w": 320, "h": 78, "group": "labeling", "role": "core", "tone": "mint"},
            {"id": "threshold", "label": "是否位于前 50%", "caption": "中位数阈值", "x": 1040, "y": 805, "w": 280, "h": 90, "group": "labeling", "role": "decision", "tone": "amber", "shape": "diamond"},
            {"id": "low", "label": "低关注标签", "x": 900, "y": 1010, "w": 230, "h": 74, "role": "exit", "tone": "graphite", "shape": "pill"},
            {"id": "high", "label": "高关注标签", "x": 1240, "y": 1010, "w": 230, "h": 74, "role": "exit", "tone": "sand", "shape": "pill"},
        ],
        "edges": [
            {"from": "raw", "to": "clean", "label": "清洗字段", "kind": "primary", "tone": "sky"},
            {"from": "clean", "to": "fields", "label": "整理数据", "kind": "primary", "tone": "sky"},
            {"from": "fields", "to": "active", "label": "筛除低活跃用户", "kind": "primary", "tone": "amber"},
            {"from": "active", "to": "verified", "label": "满足条件", "kind": "primary", "tone": "amber"},
            {"from": "verified", "to": "sample_out", "label": "形成样本", "kind": "primary", "tone": "mint"},
            {"from": "sample_out", "to": "metrics", "label": "提取互动指标", "kind": "primary", "tone": "sky"},
            {"from": "metrics", "to": "normalize", "label": "统一量纲", "kind": "primary", "tone": "sky"},
            {"from": "normalize", "to": "entropy", "label": "计算信息权重", "kind": "primary", "tone": "mint"},
            {"from": "entropy", "to": "score", "label": "合成为热度得分", "kind": "primary", "tone": "mint"},
            {"from": "score", "to": "threshold", "label": "按阈值划分", "kind": "primary", "tone": "amber"},
            {"from": "threshold", "to": "low", "label": "否", "kind": "secondary", "tone": "graphite"},
            {"from": "threshold", "to": "high", "label": "是", "kind": "primary", "tone": "sand"},
        ],
    }


def feature_spec() -> dict:
    return {
        "width": 1900,
        "height": 1120,
        "title": "文本内容特征工程总流程图",
        "subtitle": "微博帖子文本与基础字段被转化为统一模型输入矩阵",
        "direction": "lr",
        "layoutModel": "columns",
        "nodes": [
            {"id": "input", "label": "微博帖子正文与基础字段", "x": 80, "y": 500, "w": 260, "h": 90, "role": "entry", "tone": "sky"},
            {"id": "pre", "label": "文本预处理", "caption": "去噪、分词、停用词处理、字段整理", "x": 420, "y": 500, "w": 300, "h": 96, "role": "core", "tone": "sky"},
            {"id": "tfidf", "label": "TF-IDF 词项特征", "caption": "最多 5000 词项；1-2 gram", "x": 840, "y": 180, "w": 320, "h": 90, "role": "core", "tone": "sky"},
            {"id": "topic", "label": "LDA-Topic 主题特征", "caption": "15 个主题概率；主导主题；分布熵", "x": 840, "y": 340, "w": 320, "h": 96, "role": "core", "tone": "mint"},
            {"id": "stat", "label": "Stat 结构化文本特征", "caption": "长度、标点、话题、@、AI 术语等 16 项", "x": 840, "y": 510, "w": 340, "h": 100, "role": "core", "tone": "amber"},
            {"id": "time", "label": "Time 发布时间特征", "caption": "dayofweek / is_am / is_weekend / is_holiday", "x": 840, "y": 685, "w": 340, "h": 96, "role": "core", "tone": "graphite"},
            {"id": "sentiment", "label": "Sentiment 情感特征", "caption": "sentiment_score / daily index / monthly mean", "x": 840, "y": 850, "w": 340, "h": 96, "role": "core", "tone": "coral"},
            {"id": "concat", "label": "特征拼接与组合", "x": 1300, "y": 500, "w": 250, "h": 90, "role": "core", "tone": "mint"},
            {"id": "matrix", "label": "模型输入矩阵 X", "caption": "统一进入二分类预测模型", "x": 1620, "y": 435, "w": 250, "h": 90, "role": "exit", "tone": "sand", "shape": "pill"},
            {"id": "target", "label": "目标变量 y", "caption": "高关注 / 低关注", "x": 1620, "y": 620, "w": 250, "h": 84, "role": "data", "tone": "graphite"},
        ],
        "edges": [
            {"from": "input", "to": "pre", "label": "清理文本", "kind": "primary", "tone": "sky"},
            {"from": "pre", "to": "tfidf", "label": "词项向量化", "kind": "secondary", "tone": "sky"},
            {"from": "pre", "to": "topic", "label": "抽取主题分布", "kind": "secondary", "tone": "mint"},
            {"from": "pre", "to": "stat", "label": "计算文本结构", "kind": "primary", "tone": "amber"},
            {"from": "pre", "to": "time", "label": "编码发布时间", "kind": "secondary", "tone": "graphite"},
            {"from": "pre", "to": "sentiment", "label": "匹配情绪指标", "kind": "secondary", "tone": "coral"},
            {"from": "tfidf", "to": "concat", "label": "汇入矩阵", "kind": "secondary", "tone": "sky"},
            {"from": "topic", "to": "concat", "label": "汇入矩阵", "kind": "secondary", "tone": "mint"},
            {"from": "stat", "to": "concat", "label": "汇入矩阵", "kind": "primary", "tone": "amber"},
            {"from": "time", "to": "concat", "label": "汇入矩阵", "kind": "secondary", "tone": "graphite"},
            {"from": "sentiment", "to": "concat", "label": "汇入矩阵", "kind": "secondary", "tone": "coral"},
            {"from": "concat", "to": "matrix", "label": "生成 X", "kind": "primary", "tone": "mint"},
            {"from": "matrix", "to": "target", "label": "监督学习目标", "kind": "secondary", "tone": "sand"},
        ],
    }


def model_spec() -> dict:
    return {
        "width": 2000,
        "height": 1220,
        "title": "A-F 模型递进实验流程图",
        "subtitle": "以同一训练/测试划分和统一指标比较特征组与方法的递进贡献",
        "direction": "lr",
        "layoutModel": "columns",
        "nodes": [
            {"id": "a", "label": "模型 A", "caption": "TF-IDF + Time；Logistic Regression", "x": 70, "y": 270, "w": 250, "h": 95, "role": "entry", "tone": "sky"},
            {"id": "b", "label": "模型 B", "caption": "A + LDA-Topic；XGBoost", "x": 370, "y": 270, "w": 250, "h": 95, "role": "core", "tone": "sky"},
            {"id": "c", "label": "模型 C", "caption": "B + Stat；XGBoost；主解释模型", "x": 670, "y": 270, "w": 270, "h": 100, "role": "core", "tone": "mint"},
            {"id": "d", "label": "模型 D", "caption": "C + Sentiment；XGBoost", "x": 990, "y": 270, "w": 250, "h": 95, "role": "core", "tone": "mint"},
            {"id": "e", "label": "模型 E", "caption": "C + Hard Negative Mining；XGBoost", "x": 1290, "y": 270, "w": 290, "h": 100, "role": "core", "tone": "amber"},
            {"id": "f", "label": "模型 F", "caption": "C + Two-Stage XGBoost；F1≈0.764；Recall≈0.876", "x": 1640, "y": 270, "w": 300, "h": 110, "role": "exit", "tone": "sand"},
            {"id": "split", "label": "统一训练/测试划分", "caption": "test_size=0.2；random_state=42；stratify=true", "x": 420, "y": 600, "w": 420, "h": 95, "role": "support", "tone": "graphite"},
            {"id": "metric", "label": "统一评价指标", "caption": "Precision / Recall / F1 / ROC-AUC / PR-AUC / Top5% / Top10%", "x": 1050, "y": 590, "w": 500, "h": 110, "role": "data", "tone": "sky"},
            {"id": "out", "label": "输出结论", "caption": "A-F 性能对比与递进贡献判断", "x": 1180, "y": 815, "w": 350, "h": 85, "role": "exit", "tone": "mint", "shape": "pill"},
        ],
        "edges": [
            {"from": "a", "to": "b", "label": "加入主题特征", "kind": "primary", "tone": "sky"},
            {"from": "b", "to": "c", "label": "加入结构化文本", "kind": "primary", "tone": "mint"},
            {"from": "c", "to": "d", "label": "加入情感特征", "kind": "primary", "tone": "mint"},
            {"from": "d", "to": "e", "label": "加入困难负样本策略", "kind": "primary", "tone": "amber"},
            {"from": "e", "to": "f", "label": "两阶段识别", "kind": "primary", "tone": "sand"},
            {"from": "a", "to": "metric", "label": "统一评估", "kind": "secondary", "tone": "sky"},
            {"from": "c", "to": "metric", "label": "统一评估", "kind": "secondary", "tone": "mint"},
            {"from": "f", "to": "metric", "label": "统一评估", "kind": "secondary", "tone": "sand"},
            {"from": "split", "to": "metric", "label": "固定划分", "kind": "primary", "tone": "graphite"},
            {"from": "metric", "to": "out", "label": "汇总结果", "kind": "primary", "tone": "mint"},
        ],
    }


def explain_spec() -> dict:
    return {
        "width": 1900,
        "height": 1050,
        "title": "模型解释与消融分析框架图",
        "subtitle": "以模型 C 为主解释对象，结合 SHAP、局部样本和特征组消融",
        "direction": "lr",
        "layoutModel": "columns",
        "nodes": [
            {"id": "model_c", "label": "主解释模型：模型 C", "caption": "XGBoost；TF-IDF / LDA / Stat / Time", "x": 80, "y": 430, "w": 330, "h": 115, "role": "entry", "tone": "sky"},
            {"id": "model_f", "label": "对比预测模型：模型 F", "caption": "Two-Stage XGBoost", "x": 80, "y": 700, "w": 330, "h": 85, "role": "support", "tone": "graphite"},
            {"id": "global", "label": "SHAP 全局解释", "caption": "计算全局 SHAP 值；识别重要特征组", "x": 560, "y": 200, "w": 330, "h": 105, "role": "core", "tone": "mint"},
            {"id": "local", "label": "局部样本解释", "caption": "TP / TN / FP / FN；单条微博判别逻辑", "x": 560, "y": 450, "w": 330, "h": 105, "role": "core", "tone": "sky"},
            {"id": "ablation", "label": "特征组消融分析", "caption": "移除单一特征组；重新评估指标变化", "x": 560, "y": 700, "w": 330, "h": 105, "role": "core", "tone": "amber"},
            {"id": "features", "label": "重要特征组", "caption": "TF-IDF / LDA-Topic / 结构化文本 / 时间", "x": 1070, "y": 200, "w": 360, "h": 100, "role": "data", "tone": "mint"},
            {"id": "cases", "label": "典型样本类型", "caption": "高关注正确识别；低关注误判；高关注漏判", "x": 1070, "y": 450, "w": 360, "h": 100, "role": "data", "tone": "sky"},
            {"id": "marginal", "label": "特征组边际贡献", "caption": "比较 F1 / ROC-AUC / PR-AUC 变化", "x": 1070, "y": 700, "w": 360, "h": 100, "role": "data", "tone": "amber"},
            {"id": "conclusion", "label": "形成高关注预测机制解释", "caption": "主题语义、文本结构、发布时间与情绪因素", "x": 1510, "y": 470, "w": 330, "h": 110, "role": "exit", "tone": "sand", "shape": "pill"},
        ],
        "edges": [
            {"from": "model_c", "to": "global", "label": "解释全局规律", "kind": "primary", "tone": "mint"},
            {"from": "model_c", "to": "local", "label": "解释单条样本", "kind": "primary", "tone": "sky"},
            {"from": "model_c", "to": "ablation", "label": "评估特征贡献", "kind": "primary", "tone": "amber"},
            {"from": "model_f", "to": "conclusion", "label": "作为预测对照", "kind": "secondary", "tone": "graphite"},
            {"from": "global", "to": "features", "label": "识别重要性", "kind": "primary", "tone": "mint"},
            {"from": "local", "to": "cases", "label": "归纳判别逻辑", "kind": "primary", "tone": "sky"},
            {"from": "ablation", "to": "marginal", "label": "计算边际贡献", "kind": "primary", "tone": "amber"},
            {"from": "features", "to": "conclusion", "label": "汇入机制解释", "kind": "primary", "tone": "mint"},
            {"from": "cases", "to": "conclusion", "label": "汇入机制解释", "kind": "primary", "tone": "sky"},
            {"from": "marginal", "to": "conclusion", "label": "汇入机制解释", "kind": "primary", "tone": "amber"},
        ],
    }


def main() -> None:
    specs = {
        "fig_01_skill_technology_roadmap": roadmap_spec(),
        "fig_02_skill_sample_filtering_labeling": sample_label_spec(),
        "fig_03_skill_feature_engineering": feature_spec(),
        "fig_04_skill_model_progression": model_spec(),
        "fig_05_skill_explainability_ablation": explain_spec(),
    }
    for name, spec in specs.items():
        render(name, spec)
        print(f"rendered {name}")
    print(f"output: {OUT_DIR}")


if __name__ == "__main__":
    main()
