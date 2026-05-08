from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "final_thesis" / "毕业论文_final.md"


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")

    replacements = [
        ("非高热度", "低关注"),
        ("高热度", "高关注"),
        ("高热帖", "高关注帖"),
        ("潜在爆款", "潜在高关注内容"),
        ("极端爆款", "极端头部内容"),
        ("“爆款”", "“极端头部内容”"),
        ("爆款", "高关注内容"),
        ("前 20% 或前 5%", "更严格的小比例阈值"),
        ("前20%", "更严格的小比例阈值"),
        ("前 20%", "更严格的小比例阈值"),
        ("Top 10%候选集合", "Top 10% 候选集合"),
        ("Top 5%候选集合", "Top 5% 候选集合"),
        ("讨论AI话题", "讨论 AI 话题"),
        ("AI话题", "AI 话题"),
        ("模型C", "模型 C"),
        ("模型D", "模型 D"),
        ("模型E", "模型 E"),
        ("模型F", "模型 F"),
        ("模型A", "模型 A"),
        ("模型B", "模型 B"),
    ]

    for old, new in replacements:
        text = text.replace(old, new)

    # Fix phrases that become awkward after broad terminology normalization.
    text = text.replace(
        "同时，本文并不将“极端头部内容”简单理解为极少数头部内容，",
        "同时，本文并不将研究对象限定为极少数头部内容，",
    )
    text = text.replace(
        "本文并不将“极端头部内容”简单理解为极少数头部内容，",
        "本文并不将研究对象限定为极少数头部内容，",
    )
    text = text.replace(
        "采用前 50% 而非更严格的小比例阈值的目的",
        "采用前 50% 而非更严格小比例阈值的目的",
    )
    text = text.replace("低关注概率较高", "低关注概率较高")
    text = text.replace("普通样本", "低关注样本")
    text = text.replace("高热样本", "高关注样本")
    text = text.replace("现实热度完全由这些特征决定", "现实关注度完全由这些特征决定")

    MD_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
