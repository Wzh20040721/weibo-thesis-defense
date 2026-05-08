from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
PROCESS_DIR = ROOT / "final_thesis" / "process"
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.features.sentiment_features import SentimentFeatureGroup  # noqa: E402

YELLOW_V_PATH = ROOT / "data" / "clean" / "yellow_v_posts.csv"
FEATURES_PATH = ROOT / "data" / "clean" / "features" / "features_basic_clean_base.csv"

HEAT_WEIGHTS = {
    "comment_num": 0.33764626798132447,
    "star_num": 0.2371487061041565,
    "retweet_num": 0.425205025914519,
}

ENGAGEMENT_COLS = ["comment_num", "star_num", "retweet_num"]
TEXT_FEATURES = [
    "text_length",
    "question_count",
    "exclaim_count",
    "sentence_count",
    "avg_sentence_length",
    "punctuation_count",
    "punctuation_density",
    "has_link",
    "mention_count",
    "topic_count",
    "digit_count",
    "token_count",
    "type_token_ratio",
    "ai_term_count",
    "positive_hint_count",
    "negative_hint_count",
]
SENTIMENT_FEATURES = [
    ("sentiment_score", "sentiment_score"),
    ("sentiment_index_daily", "sentiment_daily"),
    ("sentiment_index_monthly_mean", "sentiment_monthly"),
]
TIME_LABELS = {
    0: "周一",
    1: "周二",
    2: "周三",
    3: "周四",
    4: "周五",
    5: "周六",
    6: "周日",
}


def load_data() -> pd.DataFrame:
    yellow_v = pd.read_csv(YELLOW_V_PATH)
    feature_cols = [
        "mid",
        *TEXT_FEATURES,
        "dayofweek",
        "is_am",
        "is_weekend",
    ]
    features = pd.read_csv(FEATURES_PATH, usecols=feature_cols)
    features = features.drop_duplicates(subset=["mid"], keep="first").copy()

    yellow_v["mid"] = pd.to_numeric(yellow_v["mid"], errors="coerce")
    features["mid"] = pd.to_numeric(features["mid"], errors="coerce")

    for col in ENGAGEMENT_COLS:
        yellow_v[col] = pd.to_numeric(yellow_v[col], errors="coerce").fillna(0.0)

    yellow_v["total_engagement"] = yellow_v[ENGAGEMENT_COLS].sum(axis=1)
    yellow_v["ln_total_engagement_plus1"] = np.log1p(yellow_v["total_engagement"])

    for col in HEAT_WEIGHTS:
        min_value = yellow_v[col].min()
        max_value = yellow_v[col].max()
        if max_value == min_value:
            yellow_v[f"{col}_norm"] = 0.0
        else:
            yellow_v[f"{col}_norm"] = (yellow_v[col] - min_value) / (max_value - min_value)

    yellow_v["heat_score"] = sum(
        HEAT_WEIGHTS[col] * yellow_v[f"{col}_norm"] for col in HEAT_WEIGHTS
    )
    threshold = yellow_v["heat_score"].quantile(0.5)
    yellow_v["is_high_attention"] = (yellow_v["heat_score"] >= threshold).astype(int)

    merged = yellow_v.merge(features, on="mid", how="left", suffixes=("", "_feat"))
    sentiment_group = SentimentFeatureGroup(
        sentiment_dir=ROOT / "data" / "raw" / "sentiment",
        cache_root=PROCESS_DIR,
    )
    sentiment_result = sentiment_group.build(
        yellow_v[["mid", "date", "publish_time"]].copy(),
        fit=True,
    )
    sentiment_df = pd.DataFrame(
        sentiment_result.matrix.toarray(),
        columns=[src for src, _ in SENTIMENT_FEATURES],
        index=yellow_v.index,
    )
    merged = pd.concat([merged, sentiment_df], axis=1)

    numeric_cols = TEXT_FEATURES + ["dayofweek", "is_am", "is_weekend"] + [src for src, _ in SENTIMENT_FEATURES]
    for col in numeric_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    return merged


def format_p_value(p_value: float) -> str:
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.3f}"


def mann_whitney_effect_size(high: pd.Series, low: pd.Series) -> tuple[float, float]:
    result = stats.mannwhitneyu(high, low, alternative="two-sided")
    n1 = len(high)
    n2 = len(low)
    mu = n1 * n2 / 2
    sigma = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z_score = (result.statistic - mu) / sigma
    effect_r = z_score / np.sqrt(n1 + n2)
    if high.mean() < low.mean():
        effect_r = -abs(effect_r)
    else:
        effect_r = abs(effect_r)
    return result.pvalue, effect_r


def cramers_v(table: pd.DataFrame) -> float:
    chi2, _, _, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    if n == 0:
        return 0.0
    min_dim = min(table.shape) - 1
    if min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def build_engagement_table(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("comment_num", "评论数"),
        ("star_num", "点赞数"),
        ("retweet_num", "转发数"),
        ("ln_total_engagement_plus1", r"\(\ln(\)总互动量 \(+1)\)"),
    ]
    rows = []
    for col, label in metrics:
        for group_value, group_label in [(0, "低关注组"), (1, "高关注组")]:
            series = df.loc[df["is_high_attention"] == group_value, col].dropna()
            rows.append(
                {
                    "指标": label,
                    "分组": group_label,
                    "均值": round(series.mean(), 3),
                    "标准差": round(series.std(), 3),
                    "中位数": round(series.median(), 3),
                    "P25": round(series.quantile(0.25), 3),
                    "P75": round(series.quantile(0.75), 3),
                    "最大值": round(series.max(), 3),
                }
            )
    return pd.DataFrame(rows)


def build_sentiment_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for src, label in SENTIMENT_FEATURES:
        series = df[src].dropna()
        high = df.loc[df["is_high_attention"] == 1, src].dropna()
        low = df.loc[df["is_high_attention"] == 0, src].dropna()
        rows.append(
            {
                "特征": label,
                "总体均值": round(series.mean(), 3),
                "高关注均值": round(high.mean(), 3),
                "低关注均值": round(low.mean(), 3),
                "中位数": round(series.median(), 3),
                "标准差": round(series.std(), 3),
            }
        )
    return pd.DataFrame(rows)


def build_time_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, groups in [
        ("is_am", [(0, "0"), (1, "1")]),
        ("is_weekend", [(0, "0"), (1, "1")]),
    ]:
        for value, label in groups:
            subset = df.loc[df[col] == value]
            rows.append(
                {
                    "维度": col,
                    "分组": label,
                    "样本量": int(len(subset)),
                    "高关注样本量": int(subset["is_high_attention"].sum()),
                    "高关注比例": round(subset["is_high_attention"].mean(), 4),
                    r"\(\ln(\)总互动量 \(+1)\) 均值": round(
                        subset["ln_total_engagement_plus1"].mean(), 3
                    ),
                }
            )

    for value, label in TIME_LABELS.items():
        subset = df.loc[df["dayofweek"] == value]
        rows.append(
            {
                "维度": "dayofweek",
                "分组": label,
                "样本量": int(len(subset)),
                "高关注样本量": int(subset["is_high_attention"].sum()),
                "高关注比例": round(subset["is_high_attention"].mean(), 4),
                r"\(\ln(\)总互动量 \(+1)\) 均值": round(
                    subset["ln_total_engagement_plus1"].mean(), 3
                ),
            }
        )
    return pd.DataFrame(rows)


def build_difference_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in [
        "text_length",
        "question_count",
        "exclaim_count",
        "sentence_count",
        "type_token_ratio",
        "ai_term_count",
    ]:
        high = df.loc[df["is_high_attention"] == 1, col].dropna()
        low = df.loc[df["is_high_attention"] == 0, col].dropna()
        p_value, effect = mann_whitney_effect_size(high, low)
        rows.append(
            {
                "特征": col,
                "高关注均值": round(high.mean(), 3),
                "低关注均值": round(low.mean(), 3),
                "检验方法": "Mann--Whitney U",
                r"\(p\) 值": format_p_value(p_value),
                "效应量": round(effect, 3),
            }
        )

    for col in ["has_link", "is_weekend"]:
        subset = df[[col, "is_high_attention"]].dropna().copy()
        subset[col] = subset[col].astype(int)
        table = pd.crosstab(subset[col], subset["is_high_attention"])
        chi2, p_value, _, _ = stats.chi2_contingency(table)
        rows.append(
            {
                "特征": col,
                "高关注均值": round(subset.loc[subset["is_high_attention"] == 1, col].mean(), 3),
                "低关注均值": round(subset.loc[subset["is_high_attention"] == 0, col].mean(), 3),
                "检验方法": "Chi-square",
                r"\(p\) 值": format_p_value(p_value),
                "效应量": round(cramers_v(table), 3),
            }
        )
    return pd.DataFrame(rows)


def build_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in [
        "text_length",
        "question_count",
        "exclaim_count",
        "sentence_count",
        "avg_sentence_length",
        "type_token_ratio",
        "ai_term_count",
        "has_link",
        "is_am",
        "is_weekend",
        "sentiment_score",
    ]:
        subset = df[[col, "heat_score", "is_high_attention"]].dropna()
        heat_corr = subset[col].corr(subset["heat_score"], method="spearman")
        label_corr = subset[col].corr(subset["is_high_attention"], method="spearman")
        rows.append(
            {
                "特征": col,
                "与综合热度得分相关": round(heat_corr, 3),
                "与高关注标签相关": round(label_corr, 3),
            }
        )
    return pd.DataFrame(rows)


def build_feature_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "Stat": TEXT_FEATURES,
        "Time": ["dayofweek", "is_am", "is_weekend"],
        "Sentiment": [src for src, _ in SENTIMENT_FEATURES],
    }
    rows = []
    for name, features in groups.items():
        corrs = []
        significant = 0
        for col in features:
            subset = df[[col, "heat_score"]].dropna()
            corr, p_value = stats.spearmanr(subset[col], subset["heat_score"])
            corrs.append(abs(corr))
            if p_value < 0.05:
                significant += 1
        rows.append(
            {
                "特征组": name,
                "特征数量": len(features),
                "平均绝对相关": round(float(np.mean(corrs)), 3),
                "显著特征数量": significant,
                "主要解释含义": {
                    "Stat": "文本组织与表达结构",
                    "Time": "发布时间背景",
                    "Sentiment": "情绪表达与情绪环境",
                }[name],
            }
        )

    rows.extend(
        [
            {
                "特征组": "Text-TFIDF",
                "特征数量": 5000,
                "平均绝对相关": np.nan,
                "显著特征数量": np.nan,
                "主要解释含义": "词项语义差异",
            },
            {
                "特征组": "LDA-Topic",
                "特征数量": 15,
                "平均绝对相关": np.nan,
                "显著特征数量": np.nan,
                "主要解释含义": "主题分布差异",
            },
        ]
    )
    order = ["Text-TFIDF", "LDA-Topic", "Stat", "Time", "Sentiment"]
    summary = pd.DataFrame(rows)
    summary["order"] = summary["特征组"].map({name: i for i, name in enumerate(order)})
    summary = summary.sort_values("order").drop(columns="order")
    return summary


def main() -> None:
    PROCESS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    build_engagement_table(df).to_csv(
        PROCESS_DIR / "ch4_engagement_by_label.csv", index=False, encoding="utf-8-sig"
    )
    build_sentiment_table(df).to_csv(
        PROCESS_DIR / "ch4_sentiment_by_attention_group.csv", index=False, encoding="utf-8-sig"
    )
    build_time_table(df).to_csv(
        PROCESS_DIR / "ch4_time_by_attention_group.csv", index=False, encoding="utf-8-sig"
    )
    build_difference_table(df).to_csv(
        PROCESS_DIR / "ch4_core_feature_tests.csv", index=False, encoding="utf-8-sig"
    )
    build_correlation_table(df).to_csv(
        PROCESS_DIR / "ch4_core_feature_correlations.csv", index=False, encoding="utf-8-sig"
    )
    build_feature_group_summary(df).to_csv(
        PROCESS_DIR / "ch4_feature_group_summary.csv", index=False, encoding="utf-8-sig"
    )

    print("Generated Chapter 4 descriptive tables.")


if __name__ == "__main__":
    main()
