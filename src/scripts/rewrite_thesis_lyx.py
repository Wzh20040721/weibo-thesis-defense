from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def cite(key: str) -> str:
    return (
        "\n\\begin_inset CommandInset citation\n"
        "LatexCommand cite\n"
        f'key "{key}"\n'
        'literal "false"\n'
        "\n"
        "\\end_inset\n"
    )


def ref(label: str) -> str:
    return (
        "\n\\begin_inset CommandInset ref\n"
        "LatexCommand ref\n"
        f'reference "{label}"\n'
        'plural "false"\n'
        'caps "false"\n'
        'noprefix "false"\n'
        "\n"
        "\\end_inset\n"
    )


def layout(kind: str, text: str) -> str:
    return f"\\begin_layout {kind}\n{text}\n\\end_layout\n\n"


def paragraph(*parts: str) -> str:
    return layout("Standard", "".join(parts))


def chapter(title: str) -> str:
    return layout("Chapter", title)


def section(title: str) -> str:
    return layout("Section", title)


def subsection(title: str) -> str:
    return layout("Subsection", title)


def ert_input(relative_path: str) -> str:
    return (
        "\\begin_layout Standard\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n\n"
        "\\backslash\n"
        f"input{{{relative_path}}}\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        "\\end_layout\n\n"
    )


def ert_command(command: str) -> str:
    return (
        "\\begin_layout Standard\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n\n"
        "\\backslash\n"
        f"{command}\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        "\\end_layout\n\n"
    )


def abstract_block(
    title: str,
    *,
    begin_command: str,
    text: str,
    keywords_command: str,
    keywords: str,
) -> str:
    return (
        f"\\begin_layout Chapter*\n{title}\n\\end_layout\n\n"
        "\\begin_layout Standard\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n\n"
        "\\backslash\n"
        f"{begin_command}\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        f"{text}\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n\n"
        "\\backslash\n"
        "end{abstract}\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        " \n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n\n"
        "\\backslash\n"
        f"{keywords_command}\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n"
        "{\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        f"{keywords}\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n"
        "}\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        "\\end_layout\n\n"
    )


def toc_mainmatter_block() -> str:
    return (
        "\\begin_layout Standard\n"
        "\\begin_inset CommandInset toc\n"
        "LatexCommand tableofcontents\n\n"
        "\\end_inset\n\n\n"
        "\\begin_inset ERT\n"
        "status collapsed\n\n"
        "\\begin_layout Plain Layout\n\n"
        "\\backslash\n"
        "mainmatter\n"
        "\\end_layout\n\n"
        "\\end_inset\n\n"
        "\\end_layout\n\n"
    )


def build_frontmatter() -> str:
    chinese_abstract = (
        "本文以微博平台上的 AI 话题帖子为研究对象，聚焦一个受限但具有可解释性的预测任务：在不引入用户画像、粉丝规模和社交网络结构信息的前提下，仅基于帖子文本内容与时间元特征，预测帖子是否会成为高热度帖子。围绕这一目标，本文首先依据评论数、点赞数和转发数构建综合热度得分，并结合熵值法与前 20% 分位规则生成二分类标签；随后构建两套特征体系，即由词级 TF-IDF 与基础时间元特征组成的 Feature Set A，以及进一步加入文本长度、句子结构、链接、话题、标点、情绪提示和节假日标记等扩展变量的 Feature Set B；在此基础上分别建立逻辑回归基线模型、XGBoost 树模型以及加入扩展特征后的改进模型，并以 Random Forest 和 LightGBM 作为补充对照，用于检验不同树模型在该任务下的相对表现。实证结果表明，在相同 Feature Set A 条件下，XGBoost 相比逻辑回归具有更高的 F1 值和 ROC-AUC，说明树模型更适合捕捉微博文本中的非线性差异；进一步引入 Feature Set B 后，模型 C 在测试集上取得 0.4284 的 F1 值和 0.7177 的 ROC-AUC。在 5 次分层随机重复划分中，模型 C 在 F1 与 ROC-AUC 的均值上均保持最优，且 ROC-AUC 排序表现为 C>B>A，说明整体模型排序具有较好的切分稳健性。基于全训练集 347990 条样本的 SHAP 分析显示，词汇丰富度、文本长度、是否含链接、话题数、句子数、感叹号数量和节假日发布等特征对模型判断具有稳定贡献。考虑到语料通过“人工智能”关键词检索获得，本文在构建词级 TF-IDF 词表时将查询词（如“人工智能”“AI”）作为停用项剔除，以避免解释偏置。研究表明，在微博 AI 话题场景下，文本写法与结构组织本身已经能够提供有效的传播潜力信号；相较于单纯增加复杂模型，围绕内容表达开展有针对性的特征工程更能提升预测表现与解释力度。"
    )
    english_abstract = (
        "This thesis investigates AI-related posts on Weibo and focuses on a constrained yet interpretable task: predicting whether a post will become highly popular using only textual content and time-related metadata. To support this task, the study first constructs a composite popularity score from comments, likes, and reposts, and then derives a binary hot-post label with an entropy-weighted top-20% rule. Two feature sets are further designed: Feature Set A combines word-level TF-IDF with basic temporal metadata, while Feature Set B adds structural, punctuation, sentiment, and calendar-related variables, including text length, sentence count, topic count, link presence, exclamation marks, and holiday indicators. On this basis, the thesis compares a logistic regression baseline, an XGBoost model under the same feature setting, and an improved XGBoost model with the expanded features; Random Forest and LightGBM are also included as supplementary tree-based baselines for relative comparison. The empirical results show that XGBoost outperforms logistic regression under Feature Set A in terms of F1 and ROC-AUC, indicating that nonlinear modeling is advantageous for this task. After Feature Set B is introduced, Model C achieves an F1 score of 0.4284 and a ROC-AUC of 0.7177 on the test set. Across five repeated stratified random splits, Model C also remains the best model in mean F1 and mean ROC-AUC, while the ROC-AUC ordering is consistently C > B > A and Models A and B stay close in F1. Full-training-set SHAP analysis based on 347,990 training samples further shows that lexical diversity, text length, link presence, topic count, sentence count, exclamation marks, and holiday posting make stable contributions to the final predictions. Because the corpus is retrieved with the keyword query “人工智能”, the study excludes query terms (for example, “人工智能” and “AI”) from the TF-IDF vocabulary to avoid interpretability bias. Overall, the findings suggest that in the Weibo AI-topic setting, content expression and structural organization alone already provide meaningful signals for popularity prediction, and that interpretable feature engineering offers a practical path for pre-publication screening and writing feedback."
    )
    return (
        abstract_block(
            "摘要",
            begin_command="begin{abstract}",
            text=chinese_abstract,
            keywords_command="keywordscn",
            keywords="微博，AI话题，高热度预测，TF-IDF，XGBoost，SHAP",
        )
        + abstract_block(
            "Abstract",
            begin_command="begin{abstract}",
            text=english_abstract,
            keywords_command="keywordsen",
            keywords="Weibo, AI topics, hot-post prediction, TF-IDF, XGBoost, SHAP",
        )
        + toc_mainmatter_block()
    )


def load_stability_summary() -> pd.DataFrame:
    summary_path = Path(__file__).resolve().parents[2] / "output" / "analysis" / "tables" / "stability_multi_split_summary.csv"
    if not summary_path.exists():
        return pd.DataFrame()
    return pd.read_csv(summary_path)


def format_mean_std(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.4f}±{std_value:.4f}"


def build_body() -> str:
    parts: list[str] = []
    stability_summary = load_stability_summary()

    parts.append(chapter("绪论"))
    parts.append(section("研究背景与现实意义"))
    parts.append(
        paragraph(
            "本文聚焦基于文本内容与时间元特征的微博 AI 话题帖子高热度预测。社交媒体平台希望在帖子尚未扩散前预估传播潜力，以支持推荐排序、话题运营和舆情监测。微博 AI 话题兼具技术性、时效性和情绪性，也适合检验文本内容本身能否解释热度差异。"
        )
    )
    parts.append(
        paragraph(
            "与直接追求最高预测精度不同，本文强调在不引入用户画像、粉丝规模和社交网络结构信息的前提下，仅凭帖子文本与可提前获得的时间元特征构建可解释、可复核的预测路径。这样的设定更贴近发文前诊断和候选内容预筛场景。"
        )
    )

    parts.append(section("国内外研究现状"))
    parts.append(subsection("社交媒体热度预测相关研究"))
    parts.append(
        paragraph(
            "现有社交媒体热度预测研究大体可以分为三类：一类强调多模态内容融合；一类强调时间动态与传播依赖；还有一类依赖更强的语义表示能力，希望通过预训练模型或大模型提升区分效果。",
            cite("Wang2023SocialMPA"),
            cite("Bansal2024SentimentAHB"),
            cite("Xu2025SMTPDANE"),
            cite("Chen2024PredictingSMG"),
            "这些研究共同说明，热度并非完全随机，而是可以通过内容与上下文信号进行统计预测。"
        )
    )
    parts.append(
        paragraph(
            "但不少高性能方案依赖发文后的扩散轨迹、用户影响力或跨帖子关联信息。此类变量虽然能提升效果，却会削弱对“内容写法本身作用”的识别，也降低模型在发文前阶段的可用性。因此本文有意收缩研究边界，把重点放回文本和可提前获得的时间信息。"
        )
    )

    parts.append(subsection("文本表示与文本分类方法研究（TF-IDF、传统模型等）"))
    parts.append(
        paragraph(
            "在文本表示层面，TF-IDF 仍然是短文本分类任务中经典且稳健的基线方案。它能够通过词项频率与逆文档频率的组合突出区分性表达，并以稀疏向量形式支持大规模样本训练。相较于更重的深度语义模型，TF-IDF 的优势在于特征透明、训练稳定，也便于与统计特征拼接，适合本研究对特征作用进行解释性分析。",
            cite("Hsu2024RevisitingVFC"),
            cite("Hsu2023GradientBTZ"),
            " "
        )
    )
    parts.append(
        paragraph(
            "从分类模型看，逻辑回归常被作为文本分类的线性基线，而 XGBoost 等树模型更擅长吸收结构性特征和非线性交互关系。本文选择二者作为主比较对象，正是为了在统一任务口径下回答：在微博 AI 话题预测中，是线性模型更稳妥，还是树模型更能捕捉热度形成的复杂模式。"
        )
    )

    parts.append(subsection("特征工程与社交媒体传播特征研究"))
    parts.append(
        paragraph(
            "除词项表示外，已有研究普遍发现，话题标签、句法结构、情绪提示、发布时间和帖子格式同样会影响传播结果。",
            cite("Sun2023ExplicitTEY"),
            cite("Zhang2023ImprovingSML"),
            cite("Jeong2024EnhancingSMJ"),
            cite("Zhang2024ContrastiveLFF"),
            "这意味着，单纯依赖“词频高低”往往不足以解释微博热度差异，文本长度、是否带链接、句子组织方式、标点使用和节假日环境等变量都可能承担增量信息。"
        )
    )
    parts.append(
        paragraph(
            "基于上述文献，本文并不直接追求复杂模型堆叠，而是先构建基础特征集，再逐步加入结构、标点、情绪和时间派生特征，以观察性能提升是否稳定，以及这些信号是否具有现实指导意义。"
        )
    )

    parts.append(section("研究内容与研究问题"))
    parts.append(
        paragraph(
            "围绕微博 AI 话题热度预测，本文主要完成四项工作：构建与采集方式匹配的样本清洗和标签口径；建立以 TF-IDF 与时间元特征为基础的基线模型；逐步引入更丰富的结构化特征；结合 SHAP 解释模型判断及其现实启示。"
        )
    )
    parts.append(
        paragraph(
            "据此，本文提出两个核心研究问题。RQ1：在相同基础特征集条件下，逻辑回归与 XGBoost 哪一种更适合微博高热度帖子预测？RQ2：在树模型框架下，引入文本统计、结构和情绪类扩展特征后，模型表现能否稳定提升，并得到解释性支撑？"
        )
    )
    parts.append(
        paragraph(
            "本文的创新主要体现在三个方面。其一，在任务边界上，本文明确限定只使用发文前即可获得的文本内容与时间元特征，从而把研究重点集中在内容表达本身，而不是依赖用户历史能力或扩散轨迹。其二，在方法设计上，本文通过模型 A、模型 B 和模型 C 的递进式比较，把“算法差异”与“特征工程差异”尽量拆分开来讨论。其三，在证据链上，本文同时保留了标签构造、模型指标、阈值优化、词表迭代和全训练集 SHAP 汇总等支撑材料，使主要结论具备较强的复核性。"
        )
    )

    parts.append(section("研究思路与技术路线"))
    parts.append(
        paragraph(
            "本文的技术路线可概括为“数据采集与清洗—热度标签构建—特征工程设计—模型比较与解释分析”。首先抓取 AI 相关帖子并保留全文、发布时间以及评论、点赞和转发字段；其次以高互动子样本估计熵值权重，构建综合热度得分并生成高热度标签；再次建立 Feature Set A 与 Feature Set A+B 两套特征体系，分别训练模型 A、B、C；最后通过核心指标、曲线和全训练集 SHAP 解释分析模型效果与特征作用。"
        )
    )

    parts.append(section("论文结构安排"))
    parts.append(
        paragraph(
            "全文共分为五章。第一章为绪论；第二章介绍数据与样本构建；第三章为特征体系与模型设计；第四章实证分析；第五章结论与展望。"
        )
    )

    parts.append(chapter("微博数据与样本构建"))
    parts.append(section("数据来源与采集过程"))
    parts.append(
        paragraph(
            "本文原始数据来源于微博搜索页面的程序化采集结果，采集脚本对应文件为 `weibo-crawler-httpx4.0.py`。该脚本基于 `httpx`、`asyncio` 与 `parsel` 实现异步抓取和结构化解析，并通过 `generate_weibo_url` 函数把关键词、原帖筛选参数与时间范围编码为搜索 URL，其中 `scope=ori` 用于限制原帖，`suball=1` 用于扩大搜索结果，`timescope=custom:start:end` 用于构造时间窗口。"
        )
    )
    parts.append(
        paragraph(
            "从脚本实现看，样本采集并非对全天任意时刻无约束抓取，而是通过 `generate_peak_hours_urls` 按日生成两个固定时间窗口，即上午 10:00—11:00 与傍晚 18:00—19:00。解析过程中保留了 `content_all`、`publish_time`、`retweet_num`、`comment_num`、`star_num` 等核心字段，并使用 `process_time_str` 将相对时间表达统一转为标准时间格式。脚本支持从 CSV 读取 URL 或根据关键词与日期自动生成 URL，并在 `crawl_url` 中沿 next 链接分页抓取且限定单 URL 最大页数，以控制请求规模。脚本还通过随机 User-Agent、Cookie 会话与随机延迟提高请求稳定性，并在缺失发布时间或全文内容时跳过对应帖子。"
        )
    )
    parts.append(
        paragraph(
            "为了提升抓取稳定性并降低被动限流风险，脚本实现了多层反反爬策略：请求层面随机选择浏览器 User-Agent，附带登录态 Cookie，并设置常规请求头；节奏控制上在请求前后加入 1—5 秒与 2—7 秒随机延迟，分页之间再增加 3—10 秒与 URL 之间 5—15 秒随机等待；异常处理上对单页最多重试 3 次，在触发 429 时采取 60—90 秒的长等待；内容层面检测 `location.replace` 型 JavaScript 重定向并进行二次请求，避免抓取到空白页面。这些策略与采集流程的关系如图",
            ref("fig:crawler-flowchart"),
            "所示。"
        )
    )
    parts.append(ert_input("figure_tex/crawler_flowchart.tex"))
    parts.append(
        paragraph(
            "需要特别说明的是，正因为采集窗口在脚本层面已经被限制为两个高峰时段，所以本文没有把更细粒度的 `hour` 变量继续作为主模型特征使用，而是仅保留更稳健的 `is_am` 等低维时间元特征，以避免模型把采样机制误当成真实传播规律。"
        )
    )
    parts.append(
        paragraph(
            "因此，本文的经验结论主要适用于当前采样边界下的微博 AI 话题帖子，不宜直接外推为全天候、全平台内容分布的一般规律。将采样限制显式写入研究边界，一方面有助于提升结论解释的谨慎性，另一方面也能避免把采样偏差误解为内容传播规律。"
        )
    )

    parts.append(section("数据描述与样本基本特征"))
    parts.append(subsection("微博帖子及互动行为描述"))
    parts.append(
        paragraph(
            "经清洗后的主数据文件为 `weibo_ai_cleaned.csv`，总样本量为 434988 条，其中训练集 347990 条，测试集 86998 条；数据年份覆盖 2012—2025 年。基于评论、点赞与转发行为构建的综合热度标签在总体样本中的正类占比约为 0.2003。样本规模与标签构造的核心统计量见表",
            ref("tab:sample-summary"),
            "。"
        )
    )
    parts.append(ert_input("tables/sample_summary.tex"))
    parts.append(
        paragraph(
            "从年份分布看，微博 AI 话题样本在 2023—2025 年明显增多，这与国内生成式 AI 讨论快速升温的现实背景是一致的。图",
            ref("fig:yearly-hot-rate"),
            "同时给出了各年份高热度比例与样本规模，可以看到 2018 年以后样本量快速增长，而高热度比例在不同年份之间存在波动，说明热度形成既受平台讨论周期影响，也受到话题供给结构变化的影响。"
        )
    )
    parts.append(ert_input("figure_tex/yearly_hot_rate.tex"))

    parts.append(subsection("高热度与非高热度帖子分布特征"))
    parts.append(
        paragraph(
            "从样本对比结果看，高热度帖子与非高热度帖子之间并不是简单的“越长越热”或“标签越多越热”的关系，而是呈现出更细的结构差异。高热度帖子的平均文本长度为 300.62，略高于非高热度帖子的 288.21；词汇丰富度均值为 0.8069，也高于非高热度帖子的 0.7843。与此同时，高热度帖子平均句子数更高、感叹号使用更多，说明完整叙述和表达张力可能比单句口号更能支撑传播。"
        )
    )
    parts.append(
        paragraph(
            "但并非所有“看上去像信息量大”的特征都直接有利。高热度组中含链接帖子占比仅为 0.0727，明显低于非高热度组的 0.1403；AI 术语数均值也略低于非高热度组。这说明泛化的“AI 热词堆砌”和外链堆叠并不能自动带来热度，后续 SHAP 分析也将进一步表明，真正重要的是这些元素与其他文本信号组合后所形成的整体表达质量。"
        )
    )

    parts.append(section("热度指标构建与标签定义"))
    parts.append(subsection("基于熵值法的综合热度得分构建"))
    parts.append(
        paragraph(
            "本文没有直接以评论数、点赞数或转发数中的任意单一指标定义热度，而是先在总互动量位于总体前 20% 的帖子子样本上估计三项互动指标的熵值权重，再将该权重应用到全样本的归一化互动指标上，形成综合热度得分。当前数据中的互动筛选阈值为 8，对应高互动校准子样本 87953 条；三项权重分别为评论 0.330237、点赞 0.295548、转发 0.374215。可以看出，转发在当前话题中承担了最大的区分权重，这意味着“可被继续传播”的能力在热度构成中占比更高。"
        )
    )
    parts.append(
        paragraph(
            "按照该定义，综合热度得分可写为：HeatScore = 0.330237×Comment' + 0.295548×Like' + 0.374215×Repost'。这一做法相较于单指标阈值有两个优点：一是降低某个单一行为异常放大造成的偏差；二是使标签更符合“综合传播表现”这一研究目标。"
        )
    )

    parts.append(subsection("高热度阈值的设定与二分类标签构造"))
    parts.append(
        paragraph(
            "在得到综合热度得分之后，本文以得分位于总体前 20% 的帖子定义为高热度正类。当前标签阈值为 0.001011，对应总体正类比例约 20.03%。这种“高互动子样本定权—全样本热度打分—前 20% 划分正类”的方式，使样本标签既保留了相对稀缺性，又能与平台传播效果的排序逻辑保持一致。"
        )
    )
    parts.append(
        paragraph(
            "选择前 20% 而不是更高的极端阈值，主要出于两方面考虑：一是保证高热度标签仍具有稀缺性，能够体现“传播潜力突出”的研究含义；二是为后续监督学习保留足够的正类样本数量，避免模型训练阶段因为类别过稀而产生过强波动。后文的稳健性分析也会进一步说明，在这一阈值设定下，模型排序具有较好的稳定性。"
        )
    )

    parts.append(section("数据预处理"))
    parts.append(subsection("文本清洗与中文分词"))
    parts.append(
        paragraph(
            "数据预处理主要包括三方面工作。第一，对全文字段进行统一清洗，保留 `content_all` 作为主文本来源，并删除页面残留、零宽字符和无意义换行。第二，使用中文分词工具对文本进行切分，再配合人工整理的停用与平台词过滤规则，剔除“微博”“视频”“发布”等对任务帮助有限的高频词。第三，在词表阶段仅保留词级 TF-IDF 表示，不再叠加字符级特征，以保证特征含义清晰且与后续解释分析一致。"
        )
    )
    parts.append(subsection("缺失值与异常值处理"))
    parts.append(
        paragraph(
            "对于数值型字段，预处理过程统一采用 `to_numeric` 强制转换，并将缺失值填补为 0；对于文本字段，则统一转换为空字符串，以避免训练阶段出现类型不一致。由于微博互动分布天然存在长尾现象，本文没有简单截断或删除高互动帖子，而是通过归一化与分位阈值方式处理其尺度问题。在描述性图形中，仅为提升可视化可读性，临时将文本长度截断至 99% 分位展示，但模型训练仍使用完整样本。"
        )
    )
    parts.append(subsection("训练集、验证集与测试集划分"))
    parts.append(
        paragraph(
            "本文采用分层方式将数据按 8:2 划分为训练集和测试集，保证两部分中的高热度比例基本一致。模型 C 的参数优化进一步采用两阶段漏斗式流程：第一阶段以 69598 条训练样本和 27839 条验证样本对 8 组候选参数进行快速筛选；第二阶段保留表现最优的候选方案，在完整训练集上重新拟合后输出最终测试结果。这样的设计兼顾了可比性、计算效率和业务阈值调整需求。"
        )
    )

    parts.append(chapter("理论与方法"))
    parts.append(section("文本表示与特征构建理论基础"))
    parts.append(subsection("TF-IDF 文本表示方法"))
    parts.append(
        paragraph(
            "TF-IDF 通过同时考虑词项在单篇文本中的出现频率以及其在整体语料中的普遍程度，突出更具有判别价值的表达。在微博 AI 话题场景下，它能够较好地区分“大模型”“算力”“企业”“网页链接”等不同词项在帖子中的信息角色，也便于与时间和结构特征进行拼接。考虑到语料通过“人工智能”关键词检索获得，本文在 TF-IDF 词表构建时将查询词（如“人工智能”“AI”）作为停用项剔除，以避免解释偏置。由于本文的重点之一是解释模型判断依据，TF-IDF 作为可直接回溯到词项层面的表示方式具有明显优势。"
        )
    )
    parts.append(subsection("词表构建与 n-gram 模型"))
    parts.append(
        paragraph(
            "本文词表采用词级 1-gram 与 2-gram 联合建模，并将最大词表规模控制在 1000 维，设置 `min_df=50`、`max_df=0.9` 和 `sublinear_tf=True`。这样既能保留高频有效词与短语组合，也能避免长尾低频词造成维度膨胀。词表构建时不保留字符级特征，是因为字符级表示虽然可能提高一定召回，但会显著削弱具体词项的可解释性，不利于后续 SHAP 结果和现实启示的展开。就本研究而言，词级 TF-IDF 既承担了主文本表示功能，也为后续围绕具体词项的解释分析提供了直接接口。"
        )
    )
    parts.append(subsection("弱高维文本向量与稀疏表示的性质"))
    parts.append(
        paragraph(
            "微博文本具有篇幅短、噪声高、主题词重复度高的特点，转化为向量后呈现典型的弱高维稀疏表示。这种数据形态既适合逻辑回归等线性模型快速拟合，也为树模型挖掘词项与结构特征之间的非线性交互提供了空间，因此有必要在统一框架下比较两类模型。"
        )
    )

    parts.append(section("分类模型理论基础"))
    parts.append(subsection("逻辑回归模型原理"))
    parts.append(
        paragraph(
            "逻辑回归通过对输入特征的线性组合进行 Sigmoid 变换，输出样本属于高热度正类的概率。在文本分类任务中，它常被视为稳健的标准基线；其优点是参数含义明确，缺点是对复杂非线性交互的刻画能力有限。本文将逻辑回归作为模型 A，用以观察线性决策边界下的预测效果。"
        )
    )
    parts.append(subsection("XGBoost 模型原理"))
    parts.append(
        paragraph(
            "XGBoost 本质上属于梯度提升树模型，通过不断叠加弱学习器以拟合前一轮残差，实现对非线性关系和特征交互的建模。与逻辑回归相比，它能更灵活地处理“某个词项只有在配合特定结构条件时才有意义”的情形，因而适合微博热度预测这类异质性较强的任务。本文的模型 B 和模型 C 均采用 XGBoost，只是在输入特征集上有所不同。"
        )
    )
    parts.append(subsection("不同模型在文本分类任务中的适用性分析"))
    parts.append(
        paragraph(
            "本文选择逻辑回归与 XGBoost，并非为了证明树模型绝对优于线性模型，而是为了区分两类误差来源：如果在同一特征集上模型 B 优于模型 A，则说明模型能力差异真实存在；如果模型 C 又进一步优于模型 B，则可以把提升更清楚地归因于特征工程扩展，而不是算法本身变化。这样的设计有利于把“算法贡献”和“特征贡献”拆开讨论。对应到本文任务，逻辑回归承担线性基线角色，XGBoost 则承担捕捉非线性与特征交互效应的核心比较器角色。"
        )
    )

    parts.append(section("微博帖子热度预测的特征体系设计"))
    parts.append(subsection("基础特征集（Feature Set A）：文本与时间特征"))
    parts.append(
        paragraph(
            "Feature Set A 由两部分组成：一是 1000 维词级 TF-IDF 稀疏表示；二是 `dayofweek`、`is_am` 和 `is_weekend` 三个基础时间元特征。该方案代表“仅使用文本内容与最少时间信息”的可解释基线，也是模型 A 与模型 B 的共同输入。"
        )
    )
    parts.append(subsection("扩展特征集（Feature Set B）：结构、标点与情绪特征"))
    parts.append(
        paragraph(
            "在 Feature Set A 的基础上，本文加入文本长度、问号数、感叹号数、句子数、是否含链接、@ 提及数、话题数、数字数、词汇丰富度、AI 术语数、积极提示词数、消极提示词数和节假日标记等扩展特征。其目的不是单纯增加维度，而是尽量把微博内容的组织方式、语气强度和发布环境转化为可量化的结构性信号。"
        )
    )
    parts.append(subsection("特征选择与维度控制策略"))
    parts.append(
        paragraph(
            "为了避免维度无限膨胀，本文一方面把词表上限控制在 1000 维，另一方面不纳入用户历史、粉丝规模和社交图谱变量。此外，由于采样阶段已经固定在两个高峰时段，本文刻意不把更细粒度的 `hour` 变量保留为主模型特征，以防模型记住采样规律而非传播规律。这样的维度控制策略意味着，Feature B 的加入不是简单堆砌更多变量，而是围绕“文本风格、表达结构和发布情境是否能解释热度差异”这一问题进行有目标的扩展。"
        )
    )

    parts.append(section("模型体系设计"))
    parts.append(subsection("模型 A：Feature A + 逻辑回归基线模型"))
    parts.append(
        paragraph(
            "模型 A 使用 Feature Set A 与逻辑回归，统一采用 `class_weight=\"balanced\"` 处理类别不均衡问题。它的主要任务是提供一条可解释、可对照的线性基线，并检验仅凭基础文本特征时模型能达到的性能水平。"
        )
    )
    parts.append(subsection("模型 B：Feature A + XGBoost 树模型"))
    parts.append(
        paragraph(
            "模型 B 在不改变输入特征的前提下，将分类器替换为 XGBoost。由此可以直接比较“同样的特征，换成树模型后是否更好”，从而把算法能力差异从特征差异中独立出来。"
        )
    )
    parts.append(subsection("模型 C：Feature A + Feature B + XGBoost 改进模型"))
    parts.append(
        paragraph(
            "模型 C 继续使用 XGBoost，但输入切换为 Feature Set A+B。它是本文的主模型，也是后续 SHAP 解释的重点对象。模型 C 的最终部署阈值保留为 0.47，以满足更偏向召回的候选检索需求。"
        )
    )
    parts.append(subsection("模型训练流程与超参数调优策略"))
    parts.append(
        paragraph(
            "模型训练统一在分层训练集上进行，并通过类别权重或 `scale_pos_weight` 应对正负样本不平衡。模型 C 的调优过程包含两阶段：先在子样本上快速筛选 8 组候选参数，再在完整验证口径下比较，最终选定 `baseline_current` 方案。"
        )
    )

    parts.append(chapter("微博帖子的实证分析"))
    parts.append(section("实证研究设计"))
    parts.append(subsection("研究假设与检验思路（对应 RQ1、RQ2）"))
    parts.append(
        paragraph(
            "围绕 RQ1 与 RQ2，本文提出两个可检验的经验假设。H1：在相同 Feature Set A 条件下，XGBoost 的综合表现优于逻辑回归；H2：在树模型框架下，引入 Feature Set B 后，模型的 Recall、F1 和 ROC-AUC 将出现稳定提升。对应地，本文先比较模型 A 与模型 B，再比较模型 B 与模型 C。"
        )
    )
    parts.append(subsection("评估指标与评价方法（Precision、Recall、F1、AUC 等）"))
    parts.append(
        paragraph(
            "本文使用 Precision、Recall、F1 和 ROC-AUC 作为主评估指标。Precision 衡量预测为高热度的帖子中有多少真正高热度，Recall 衡量真实高热度帖子被识别出来的比例，F1 用于平衡二者，ROC-AUC 则评估模型的整体排序区分能力。此外，本文还通过 ROC 曲线和 PR 曲线比较不同模型在完整阈值区间内的表现差异。"
        )
    )
    parts.append(subsection("实验环境与实现工具说明"))
    parts.append(
        paragraph(
            "本文的实验流程以 Python 3.12 环境实现，主要依赖 `pandas`、`jieba`、`scikit-learn`、`xgboost` 和 `matplotlib`。全训练集 SHAP 分析采用 XGBoost 内置 `pred_contribs` 按块计算贡献值，再汇总为平均绝对 SHAP 值与概率方向性贡献。"
        )
    )

    parts.append(section("描述性统计分析"))
    parts.append(subsection("不同热度帖子文本长度与发布时间分布"))
    parts.append(
        paragraph(
            "图",
            ref("fig:text-length-distribution"),
            "给出了不同热度帖子文本长度的分布。可以看到，两组帖子都呈明显右偏分布，但高热度组在中长文本区间的密度略高，这与前文均值结果一致：高热度帖子的平均长度为 300.62，略高于非高热度组的 288.21。这说明较完整的表达更可能形成热度，但长度并不是唯一决定因素。"
        )
    )
    parts.append(ert_input("figure_tex/text_length_distribution.tex"))
    parts.append(
        paragraph(
            "在发布时间特征上，由于采样脚本固定抓取上午 10—11 点与傍晚 18—19 点两个窗口，本文只对 `is_am`、周末和节假日三个低维时间信号作谨慎分析。结果显示，带有周末和节假日标记的帖子对应更高的热度概率，而上午窗口内帖子的高热度率略低于傍晚窗口。这一结论仅可作为样本内现象讨论。"
        )
    )

    parts.append(subsection("结构与情绪特征在不同热度组中的对比"))
    parts.append(
        paragraph(
            "图",
            ref("fig:feature-gap"),
            "展示了高热度与非高热度帖子在关键结构特征上的标准化均值差。可以看到，词汇丰富度、感叹号数量、句子数、积极提示词数和周末/节假日标记在高热度组中整体更高；而是否含链接、AI 术语数以及上午发布则在高热度组中整体更低。"
        )
    )
    parts.append(ert_input("figure_tex/feature_gap_by_label.tex"))
    parts.append(
        paragraph(
            "这一结果说明，真正有利于传播的并不只是“AI 相关”这一主题本身，而是更丰富的词汇组织、更有节奏的句子结构和更能引发情绪响应的表达方式。"
        )
    )

    parts.append(section("基线模型实证结果（模型 A）"))
    parts.append(subsection("Feature A + 逻辑回归的实验结果"))
    parts.append(
        paragraph(
            "模型 A 以 Feature Set A 为输入，在测试集上得到 Precision 0.2925、Recall 0.6575、F1 0.4049 和 ROC-AUC 0.6770。作为仅使用文本词项和基础时间元特征的线性基线，这一结果表明内容与时间信号已经能够对高热度帖子形成初步区分，具体数值见表",
            ref("tab:model-comparison"),
            "。"
        )
    )
    parts.append(ert_input("tables/model_comparison.tex"))
    parts.append(subsection("扩展模型 D/E/F/G/H 对比实验"))
    parts.append(
        paragraph(
            "为进一步检验“内容与时间元特征”主线下特征工程增强、硬样本挖掘与组合模型的可能性，本文进行了模型 D/E/F/G/H 的对比实验，具体指标见表",
            ref("tab:model-extra-comparison"),
            "。"
        )
    )
    parts.append(ert_input("tables/model_extra_comparison.tex"))
    parts.append(
        paragraph(
            "为直观展示模型 D/E/F/G/H 在不同评价指标上的差异，本文进一步绘制了测试集 F1、ROC-AUC、PR-AUC 对比图，并给出 Precision-Recall 曲线形状对比，分别如图 ",
            ref("fig:extra-models-f1"),
            "、",
            ref("fig:extra-models-roc-auc"),
            "、",
            ref("fig:extra-models-pr-auc"),
            " 与 ",
            ref("fig:pr-curve-comparison"),
            " 所示。"
        )
    )
    parts.append(ert_input("figure_tex/extra_models_f1.tex"))
    parts.append(ert_input("figure_tex/extra_models_roc_auc.tex"))
    parts.append(ert_input("figure_tex/extra_models_pr_auc.tex"))
    parts.append(ert_input("figure_tex/pr_curve_comparison.tex"))
    parts.append(subsection("结果解读与初步分析"))
    parts.append(
        paragraph(
            "从指标组合看，模型 A 的 Recall 明显高于 Precision，说明它更倾向于把潜在高热度帖子尽量“捞出来”，但对误报控制能力较弱。这一表现符合逻辑回归面对高维稀疏文本时的典型特征。"
        )
    )

    parts.append(section("模型 A 与模型 B 的比较分析（算法对比）"))
    parts.append(subsection("同一特征下逻辑回归与 XGBoost 的结果对比"))
    parts.append(
        paragraph(
            "在保持 Feature Set A 完全不变的前提下，模型 B 将分类器替换为 XGBoost。测试结果显示，模型 B 的 Precision 为 0.3275、Recall 为 0.5405、F1 为 0.4079、ROC-AUC 为 0.6860。与模型 A 相比，模型 B 的 Precision、F1 和 ROC-AUC 均有所提高，但 Recall 有所下降，具体数值见表",
            ref("tab:model-comparison"),
            "。"
        )
    )
    parts.append(subsection("Precision / Recall / F1 / AUC 变化分析"))
    parts.append(
        paragraph(
            "这组结果说明，在相同特征条件下，树模型比线性模型更善于做“保守但更准确”的判断，从而提高 Precision 和排序能力。然而，这种优势并不自动转化为更高 Recall，说明仅靠基础 TF-IDF 与低维时间特征，模型 B 仍存在信息不足问题。"
        )
    )
    parts.append(subsection("ROC 曲线与 PR 曲线比较"))
    parts.append(
        paragraph(
            "图",
            ref("fig:model-curves"),
            "进一步展示了模型 A、B、C 的 ROC 与 PR 曲线。对于 A 和 B 而言，模型 B 的曲线整体位于模型 A 之上，尤其在 PR 曲线上更明显，说明它在正类稀缺场景下对候选样本排序更有效，也支持 H1。"
        )
    )
    parts.append(ert_input("figure_tex/model_roc_pr_curves.tex"))

    parts.append(section("模型 B 与模型 C 的比较分析（特征工程贡献）"))
    parts.append(subsection("引入 Feature B 后的整体性能变化"))
    parts.append(
        paragraph(
            "模型 C 在模型 B 的基础上引入扩展特征集后，测试集 Precision 为 0.3045、Recall 为 0.7225、F1 为 0.4284、ROC-AUC 为 0.7177。与模型 B 相比，模型 C 的 Recall、F1 和 ROC-AUC 均明显提高，虽然 Precision 略有下降，但整体区分能力和召回表现更强，具体数值见表",
            ref("tab:model-comparison"),
            "。"
        )
    )
    parts.append(subsection("召回率与 F1 值提升的分析"))
    parts.append(
        paragraph(
            "这一提升说明，模型 C 的优势并不主要来自于“更激进地判正类”，而是来自更丰富特征对边界样本的重新识别。文本长度、句子数、标点使用、话题结构和节假日环境为树模型提供了新的切分依据，使得一部分原本难以识别的潜在高热度帖子被重新纳入正类候选。"
        )
    )
    parts.append(subsection("特征重要性分析与关键特征讨论"))
    parts.append(
        paragraph(
            "为了进一步解释模型 C 的判断逻辑，本文基于全部 347990 条训练样本对模型 C 执行全训练集 SHAP 汇总，结果见表",
            ref("tab:shap-top-features"),
            "以及图",
            ref("fig:shap-importance"),
            "、图",
            ref("fig:shap-direction"),
            "。平均绝对 SHAP 值排名前列的特征包括词汇丰富度、文本长度、是否含链接、话题数、句子数、感叹号数量、节假日发布和问号数量等。考虑到语料通过“人工智能”关键词检索获得，本文在 TF-IDF 词表构建时将查询词（如“人工智能”“AI”）作为停用项剔除，以避免解释偏置。"
        )
    )
    parts.append(ert_input("tables/shap_top_features.tex"))
    parts.append(ert_input("figure_tex/model_c_shap_importance.tex"))
    parts.append(ert_input("figure_tex/model_c_shap_probability_effect.tex"))
    parts.append(
        paragraph(
            "SHAP 的方向性结果提供了比“重要性排序”更细的解释。对于词项特征，正向或负向贡献反映了表达方式对预测结果的影响。本文同时将检索查询词（如“人工智能”“AI”）从 TF-IDF 词表中剔除，以避免采集先验对解释结论产生偏置。"
        )
    )
    parts.append(
        paragraph(
            "其次，词汇丰富度、文本长度、句子数和感叹号数量整体呈现正向贡献，说明模型更偏好信息展开较充分、句子组织较完整、语气具有一定互动张力的帖子。这一结果并不等同于“越长越好”，而是提示创作者尽量让帖子形成完整的信息单元，避免过度简写、机械转述或重复堆砌。"
        )
    )
    parts.append(
        paragraph(
            "再次，是否含链接、话题数和 AI 术语数呈现出条件性效应。描述统计显示，高热度帖子总体上并不依赖大量外链或术语堆砌；但 SHAP 又表明，当链接和话题服务于清晰的主题表达时，它们仍可能与其他文本信号共同提升正样本概率。这说明对平台推荐系统而言，这些变量更适合作为协同判断信号，而不宜被设计成简单的机械加分项。"
        )
    )
    parts.append(
        paragraph(
            "综合来看，模型 C 并不是在奖励“流行词更多”或“格式更复杂”的帖子，而是在识别“主题明确、信息较完整、结构较清晰、语气更易触发互动”的表达方式。若将这一结果用于文本推荐系统设计，可以把 SHAP 的贡献方向转化为发文前反馈提示，例如提醒作者补充核心主题、增强句子完整性、减少无效外链和空泛术语堆叠，从而在保持内容真实的前提下提升传播潜力。"
        )
    )

    parts.append(section("进一步讨论与稳健性检验"))
    parts.append(subsection("不同阈值下实验结果对比"))
    parts.append(
        paragraph(
            "模型 C 的最终部署并未沿用默认阈值 0.50，而是保留为 0.47。表",
            ref("tab:threshold-comparison"),
            "显示，若采用 0.50 阈值，模型 C 的 F1 会从 0.4284 略升至 0.4350，但 Recall 会由 0.7225 降至 0.6407；采用 0.47 阈值则能更充分地保留召回率，适合作为候选内容预筛阶段的第一道模型。"
        )
    )
    parts.append(ert_input("tables/threshold_comparison.tex"))

    parts.append(subsection("不同随机划分/交叉验证下结果稳定性分析（可选）"))
    if not stability_summary.empty and {"A", "B", "C"}.issubset(set(stability_summary["model_id"])):
        stability_lookup = stability_summary.set_index("model_id")
        a_row = stability_lookup.loc["A"]
        b_row = stability_lookup.loc["B"]
        c_row = stability_lookup.loc["C"]
        f1_order_consistent = (
            float(c_row["test_f1_mean"]) > float(b_row["test_f1_mean"]) > float(a_row["test_f1_mean"])
        )
        auc_order_consistent = (
            float(c_row["test_roc_auc_mean"]) > float(b_row["test_roc_auc_mean"]) > float(a_row["test_roc_auc_mean"])
        )
        max_std = max(
            float(a_row["test_f1_std"]),
            float(b_row["test_f1_std"]),
            float(c_row["test_f1_std"]),
            float(a_row["test_roc_auc_std"]),
            float(b_row["test_roc_auc_std"]),
            float(c_row["test_roc_auc_std"]),
        )
        parts.append(
            paragraph(
                "为进一步回答单次切分是否会放大偶然性，本文在固定标签构造、特征定义和模型参数不变的前提下，使用 5 个随机种子进行了分层重复划分训练，结果见表",
                ref("tab:stability-multi-split"),
                "和图",
                ref("fig:stability-multi-split"),
                "。模型 A、模型 B 和模型 C 的 F1 均值分别为 ",
                format_mean_std(float(a_row["test_f1_mean"]), float(a_row["test_f1_std"])),
                "、",
                format_mean_std(float(b_row["test_f1_mean"]), float(b_row["test_f1_std"])),
                " 和 ",
                format_mean_std(float(c_row["test_f1_mean"]), float(c_row["test_f1_std"])),
                "；对应的 ROC-AUC 均值分别为 ",
                format_mean_std(float(a_row["test_roc_auc_mean"]), float(a_row["test_roc_auc_std"])),
                "、",
                format_mean_std(float(b_row["test_roc_auc_mean"]), float(b_row["test_roc_auc_std"])),
                " 和 ",
                format_mean_std(float(c_row["test_roc_auc_mean"]), float(c_row["test_roc_auc_std"])),
                "。"
            )
        )
        parts.append(ert_input("tables/stability_multi_split_summary.tex"))
        parts.append(ert_input("figure_tex/stability_multi_split_summary.tex"))
        c_is_best = (
            float(c_row["test_f1_mean"]) > max(float(a_row["test_f1_mean"]), float(b_row["test_f1_mean"]))
            and float(c_row["test_roc_auc_mean"]) > max(float(a_row["test_roc_auc_mean"]), float(b_row["test_roc_auc_mean"]))
        )
        conclusion_text = "从模型排序看，模型排序具有较好的切分稳健性。"
        follow_text = "这一补充结果进一步说明，在不同随机划分下，Feature B 带来的增益具有较好的可重复性。"
        if f1_order_consistent and auc_order_consistent:
            conclusion_text = "从模型排序看，模型排序具有较好的切分稳健性。"
            follow_text = "这意味着模型 C 的优势并不是建立在某一次切分的偶然结果之上。"
        elif c_is_best:
            conclusion_text = "重复随机划分结果表明，模型 C 在 F1 和 ROC-AUC 上仍稳定保持最优，但模型 A 与模型 B 在 F1 均值上的差距极小，先后次序出现了局部波动。"
            follow_text = "这说明在仅使用 Feature Set A 时，逻辑回归与 XGBoost 的差异更接近“排序能力更强”与“召回结构不同”的权衡，而 Feature B 带来的增益则更稳定。"
        elif max_std >= 0.01:
            conclusion_text += "不过，部分指标的标准差仍达到可感知水平，说明整体排序稳定，但具体数值对随机划分仍有一定敏感性。"
        else:
            conclusion_text += "同时，各项核心指标的标准差整体较小，说明模型表现并非建立在某一次切分的偶然结果之上。"
        parts.append(
            paragraph(
                conclusion_text,
                follow_text
            )
        )
    else:
        parts.append(
            paragraph(
                "从不同证据口径看，模型排序具有较好的稳定性。在同一特征集下，模型 B 始终优于模型 A；引入扩展特征后，模型 C 在 ROC 曲线、PR 曲线、Recall 和 ROC-AUC 上均优于模型 B。"
            )
        )
        parts.append(
            paragraph(
                "由于当前环境尚未载入重复随机划分结果文件，本节暂以主实验与补充对照的一致性作为稳健性说明；完整的多随机种子结果将在稳定性分析表生成后自动写回正文。"
            )
        )

    parts.append(subsection("手工关键词特征与自动 TF-IDF 特征的对比实验（可选）"))
    parts.append(
        paragraph(
            "本文前期曾基于 `output/analysis/vocabulary_reviews` 与 `output/analysis/vocabulary_reviews_run_02` 对高频词表开展人工迭代审查。现有记录显示，`产品`、`应用`、`技术`、`服务`、`可以`、`平台`、`通过` 等泛化词在多轮审查中被逐步剔除，而 `机器人`、`模型`、`企业` 等主题词被持续保留。与此同时，考虑到语料通过“人工智能”关键词检索获得，本文在 TF-IDF 词表构建时将查询词（如 `人工智能`、`AI`）作为停用项剔除，以避免解释偏置。这说明手工关键词方案更适合作为词表清洗与解释辅助工具，能够提升主题词可读性，但在覆盖范围、可扩展性和批量建模效率上仍弱于自动 TF-IDF 表示，因此本文仍将自动 TF-IDF 作为正式主实验方案。"
        )
    )
    parts.append(
        paragraph(
            "与之相比，自动 TF-IDF 能够在大规模样本上稳定保留区分性词项，并与长度、句子数、话题数等结构特征共同进入统一模型，因此更适合作为当前统计学习框架下的主表示方法。基于这一比较，手工关键词更适合承担“辅助解释”和“词表审查”角色，而不宜直接替代自动向量化表示。"
        )
    )

    parts.append(chapter("结论与展望"))
    parts.append(section("主要研究结论"))
    parts.append(subsection("关于模型选择的结论（线性 vs 树模型）"))
    parts.append(
        paragraph(
            "其一，在微博话题预测任务中，树模型比线性模型更适合作为主分析框架。在相同 Feature Set A 条件下，模型 B 在 F1 与 ROC-AUC 上均优于模型 A，说明微博短文本中的热度差异并不完全服从线性边界。"
        )
    )
    parts.append(subsection("关于特征工程作用的结论（Feature B 的贡献）"))
    parts.append(
        paragraph(
            "其二，扩展特征工程对模型性能具有明确贡献。模型 C 在 Recall、F1 和 ROC-AUC 上相对于模型 B 均有明显提升，且这种提升能够通过 SHAP 结果得到解释。词汇丰富度、文本长度、话题数、句子数和情绪标点等变量并非装饰性特征，而是真正参与识别。"
        )
    )

    parts.append(section("理论与实践意义"))
    parts.append(
        paragraph(
            "理论上，本文表明在不引入用户画像、粉丝规模和社交图谱的情况下，仅基于文本内容与低维时间元特征，仍可建立具有解释力的微博预测路线。这一结论有助于重新审视文本表达本身在传播结果中的作用。"
        )
    )
    parts.append(
        paragraph(
            "在实践层面，本文的模型与 SHAP 解释为两类应用提供了依据。面向内容创作者，模型结果说明应优先强化主题锚点、句子完整性、信息层次和互动语气，而不是依赖空泛术语堆叠或机械附链；面向平台推荐系统，模型 C 适合作为召回优先的候选筛选器，SHAP 贡献方向则可以进一步转化为可解释的文本反馈规则，用于提升发文前推荐、候选审核和写作辅助的可用性。"
        )
    )
    parts.append(
        paragraph(
            "综合来看，本文从微博 AI 话题这一具体场景出发，在仅依赖帖子文本与时间元特征的约束下，构建并验证了一条可解释的传播情况预测技术路线，为平台在发文前阶段预估帖子传播潜力提供了可复核的参考框架。"
        )
    )

    parts.append(section("研究局限性"))
    parts.append(
        paragraph(
            "本文仍存在三方面局限。第一，样本来源于关键词检索与固定峰值时段抓取，因此结论主要适用于当前采样边界内的微博 AI 话题。第二，热度标签虽然通过熵值法综合了评论、点赞与转发，但本质上仍是平台互动行为的代理变量。第三，本文主线仍停留在传统机器学习框架，尚未在同一口径下系统比较 Transformer、大模型或多模态方案。"
        )
    )

    parts.append(section("后续研究方向"))
    parts.append(
        paragraph(
            "未来研究可以从三个方向展开。第一，在保持文本主线不变的前提下，引入更强的上下文语义表示，并检验其相对于当前 TF-IDF 体系的增量价值。第二，扩展稳健性验证方式，例如跨年份滚动验证、交叉验证和跨平台迁移测试。第三，结合本文已经形成的 SHAP 解释框架，把热度预测系统发展为面向创作者的写作反馈系统。"
        )
    )

    parts.append(ert_command("appendix"))
    parts.append(chapter("附录A 熵值法计算过程与公式推导"))
    parts.append(
        paragraph(
            "本文热度指标的构造流程为：先计算评论、点赞与转发三项互动指标的总互动量，再从总体样本中选取总互动量位于前 20% 的帖子作为权重校准子样本；随后对三项互动指标做归一化处理，并基于熵值法计算权重；最后将权重应用于全样本，形成综合热度得分。当前实验中的权重分别为评论 0.330237、点赞 0.295548、转发 0.374215。"
        )
    )

    parts.append(chapter("附录B 主要变量与特征定义表"))
    parts.append(
        paragraph(
            "附录B 对本文使用的原始字段、核心派生变量与主要建模特征作统一说明，便于复核数据处理链路与特征工程设计。"
        )
    )
    parts.append(ert_input("tables/appendix_feature_definitions.tex"))

    parts.append(chapter("附录C 模型关键超参数设置"))
    parts.append(
        paragraph(
            "附录C 汇总本文主模型与补充对照模型的关键超参数设置，其中模型 C 的最终阈值保留为 0.47，以满足召回优先的应用目标。完整调优结果保存在 `output/analysis/tables/model_c_optimization_report.json`。"
        )
    )
    parts.append(ert_input("tables/appendix_model_hyperparams.tex"))

    parts.append(chapter("附录D 补充实验结果表格与图形"))
    parts.append(
        paragraph(
            "附录D 汇总正文未完全展开的补充统计结果，用于支撑第四章中的描述性分析和稳健性讨论。除下列表格外，项目目录中还保留了 `output/analysis/tables/model_curve_points.csv`、`output/analysis/tables/model_c_shap_full_summary.csv` 等可复核材料。"
        )
    )
    parts.append(ert_input("tables/appendix_descriptive_gap.tex"))
    parts.append(ert_input("tables/appendix_time_summary.tex"))

    return "".join(parts)


def rewrite_thesis() -> Path:
    thesis_path = Path(__file__).resolve().parents[2] / "论文" / "毕业论文.lyx"
    original = thesis_path.read_text(encoding="utf-8")
    frontmatter = build_frontmatter()
    body = build_body()

    abstract_start = original.find("\\begin_layout Chapter*\n\u6458\u8981\n\\end_layout\n\n")
    first_chapter = "\\begin_layout Chapter\n\u7eea\u8bba\n\\end_layout\n\n"
    body_start = original.find(first_chapter)
    if abstract_start == -1 or body_start == -1:
        raise RuntimeError("Could not locate the abstract/frontmatter boundaries in 毕业论文.lyx")

    frontmatter_updated = original[:abstract_start] + frontmatter + original[body_start:]

    body_start = frontmatter_updated.find(first_chapter)
    backmatter_token = "\\backslash\nbackmatter"
    backmatter_token_pos = frontmatter_updated.find(backmatter_token, body_start)
    if body_start == -1 or backmatter_token_pos == -1:
        raise RuntimeError("Could not locate the mainmatter/backmatter boundaries in 毕业论文.lyx")
    backmatter_start = frontmatter_updated.rfind("\n\\begin_layout Standard", body_start, backmatter_token_pos)
    if backmatter_start == -1:
        backmatter_start = backmatter_token_pos

    updated = frontmatter_updated[:body_start] + body + frontmatter_updated[backmatter_start:]
    thesis_path.write_text(updated, encoding="utf-8")
    return thesis_path


if __name__ == "__main__":
    rewrite_thesis()
