"""查看LDA Topic的关键词

使用方法：
```bash
cd d:/LearningResources/毕业论文
$env:PYTHONPATH="d:/LearningResources/毕业论文/src"
python src/scripts/show_topic_words.py
```

这将显示每个topic的top关键词，帮助你理解每个topic代表什么主题。
"""

from pathlib import Path
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weibo_thesis.data import load_cleaned_data
from weibo_thesis.features.topic_features import TopicFeatureGroup


def main():
    print("=" * 80)
    print("LDA Topic 关键词查看工具")
    print("=" * 80)
    print()

    # 加载数据
    print("正在加载数据...")
    df = load_cleaned_data()
    print(f"数据加载完成: {len(df)} 条微博")
    print()

    # 构建Topic特征
    print("正在训练LDA模型（可能需要几分钟）...")
    topic_group = TopicFeatureGroup(
        n_topics=15,  # 可以修改为你的配置
        max_features=3000,
        min_df=30,
        max_df=0.85,
        exclude_ai_topics=True,
    )

    result = topic_group.build(df, fit=True)

    if not result.metadata or "topic_words" not in result.metadata:
        print("错误: 无法获取topic words")
        return

    topic_words = result.metadata["topic_words"]
    excluded_ai_topics = result.metadata.get("excluded_ai_topics", [])

    print()
    print("=" * 80)
    print(f"LDA Topic 分析结果（共 {len(topic_words)} 个topic）")
    print("=" * 80)
    print()

    # 显示每个topic的关键词
    for i, words in enumerate(topic_words):
        is_excluded = i in excluded_ai_topics
        status = "[已排除 - AI相关]" if is_excluded else ""
        print(f"Topic {i:2d} {status}")
        print(f"  关键词: {', '.join(words[:10])}")
        print()

    print("=" * 80)
    print("说明:")
    print("- Topic X 表示第X个主题")
    print("- 关键词显示了该主题最重要的10个词")
    print("- [已排除] 的topic被判定为AI相关主题，已从特征中移除")
    print("=" * 80)
    print()

    # 保存到CSV
    output_path = Path("d:/LearningResources/毕业论文/output/topic_words_summary.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, words in enumerate(topic_words):
        is_excluded = i in excluded_ai_topics
        rows.append({
            "topic_id": i,
            "is_excluded": is_excluded,
            "top_words": ", ".join(words[:10]),
            "all_words": ", ".join(words),
        })

    df_export = pd.DataFrame(rows)
    df_export.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Topic摘要已保存到: {output_path}")
    print()


if __name__ == "__main__":
    main()
