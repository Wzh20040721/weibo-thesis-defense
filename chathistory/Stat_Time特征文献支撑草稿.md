# Stat 与 Time 特征文献支撑草稿

说明：这份草稿用于支撑论文中的 `Stat` 与 `Time` 两组特征设计。它们并不是“拍脑袋”拼出来的，而是来自社交媒体流行度预测、文本传播分析与短文本特征工程文献中反复出现的常见维度。仓库内 `references/all_papers_summary.json` 也已经记录了类似特征，如 `title characters count`、`week in year`、`day`、`hour`、`tag embedding`，说明这一类维度在现有文献脉络中是有据可依的。

## 1. Stat 内部子组：为什么这些维度合理

| 子组 | 设计理由 | 可引用论文 | citekey |
|---|---|---|---|
| 长度 / 复杂度 | 标题长度、词数、字符数、句子或表达复杂度，常被当作最轻量、最稳健的文本统计特征，用于在线内容热度与标题影响分析。 | Social Media Popularity Prediction 相关特征工程；标题-only 热度预测；Reddit 标题影响分析 | `@he2019feature` `@gao2014effective` `@stokowiec2017shallow` `@weissburg2022judging` |
| 标点与问句 / 感叹 | 问号、感叹号、重复标点、特殊标点能反映情绪强度、互动意图和表达方式，在短文本和社交文本任务中很常见。 | 短文本特征抽取；社交媒体文本抽取；特征抽取技术综述 | `@sawhney2018computational` `@morgan2014information` `@kamruzzaman2023efficient` |
| 话题标签 / 链接 / 提及 | hashtag、URL、@mention 直接对应扩散机制、话题锚点和跨用户传播入口，在 Twitter / 微博 / Instagram 热度预测中是高频结构特征。 | Twitter 热门消息预测；微博热度预测；社交传播与标签推荐 | `@hong2011predicting` `@bao2013popularity` `@bandari2012pulse` `@gao2014effective` |
| 数字与术语密度 | 数字、专有名词、技术术语、领域词的密度，常用来刻画内容的信息性、专业性和可传播性，也便于区分“描述性内容”和“观点/话题内容”。 | 短文本特征抽取；Twitter 文本与参与度分析；社交媒体信息抽取 | `@sawhney2018computational` `@toraman2022social` `@morgan2014information` |
| 词汇丰富度 | 词汇多样性、类型-标记比、稀有词比例、词汇覆盖等，能够反映文本表达的压缩程度和信息密度，适合短文本预测任务。 | 社交媒体文本抽取；文本特征与用户特征比较；情绪/特征提取评估 | `@morgan2014information` `@tiwari2017normalization` `@toraman2022social` `@krstovski2022evons` |

### 1.1 长度 / 复杂度

这一类特征在社交媒体热度预测中最常见，也最容易解释。`title characters count`、标题词数、帖子长度、平均词长等变量，往往可以作为内容信息量的粗粒度代理。仓库 summary 里记录的 `Feature Construction for Posts and Users Combined with LightGBM for Social Media Popularity Prediction` 甚至直接把标题长度、单词数量作为数值特征，说明长度类变量在流行度预测中并不边缘。标题-only 热度预测和 Reddit 标题影响分析也进一步表明，即使只看极短文本，长度与表述方式依然可能提供稳定信号 [@he2019feature; @gao2014effective; @stokowiec2017shallow; @weissburg2022judging]。

### 1.2 标点与问句 / 感叹

问号、感叹号、重复标点以及其他强调性标记，常被视为短文本中的语气和互动线索。短文本特征抽取工作通常会把这类标点和句法外观特征与词汇、情绪特征并列处理，因为它们能在内容极短的情况下补充表达强度与主观性信息。对社交媒体文本进行资源受限特征评估的研究，也把这类外观特征视为轻量、可解释的传统特征之一 [@sawhney2018computational; @morgan2014information; @kamruzzaman2023efficient]。

### 1.3 话题标签 / 链接 / 提及

hashtag、URL、@mention 并不是附属噪声，而是社交媒体传播机制的一部分。hashtag 往往承担话题归类与发现功能，URL 连接外部信息源，@mention 则直接触发跨用户可见性和扩散路径。早期 Twitter / 微博 热度预测研究就已经将这类结构信号纳入分析框架，后续工作还进一步讨论了标签推荐、提及扩散和标签流行度预测，这说明它们是社交传播建模里的惯用维度，而不是临时想出来的补丁 [@hong2011predicting; @bao2013popularity; @bandari2012pulse; @gao2014effective]。

### 1.4 数字与术语密度

数字、技术术语、领域词和实体密度，往往对应更强的信息承载能力。对于短文本而言，术语密度高的帖子通常更偏事实陈述、知识分享或事件信息，而数字密度则可能反映事件、指标或可验证事实的出现频率。短文本特征抽取、Twitter 文本参与度分析以及社交媒体信息抽取类论文，都把这类变量视为可计算且有解释性的传统特征 [@sawhney2018computational; @toraman2022social; @morgan2014information]。

### 1.5 词汇丰富度

词汇丰富度描述的是文本在有限长度内的表达多样性。对于社交媒体帖子，这类指标可以近似反映表达是否压缩、是否依赖少量重复词、是否包含更高信息密度的词汇组合。社交媒体文本处理与信息抽取文献通常会把词汇分布、词形变化、词汇覆盖和语料统计特征作为基础维度；而对标签和新闻类短文本的研究也提示，越简洁的文本越需要依赖这类统计信号来补足语义判断 [@morgan2014information; @tiwari2017normalization; @toraman2022social; @krstovski2022evons]。

## 2. Time 特征：为什么保留星期、上午/时段、周末

| 子组 | 设计理由 | 可引用论文 | citekey |
|---|---|---|---|
| 星期 | 周一到周日的受众在线习惯、工作/休闲节奏和平台活跃度并不均匀，星期变量常被用于刻画周期性曝光差异。 | 社交媒体新闻热度预测；微博热度预测；内容特征与时间特征工程 | `@bandari2012pulse` `@gao2014effective` `@he2019feature` |
| 上午 / 时段 | 不同时段决定了帖子被看到和被互动的时间窗口，尤其对短生命周期内容更关键。 | Instagram 参与度与发布时间研究；微博热度预测；SMP 特征工程 | `@bandari2012pulse` `@he2019feature` |
| 周末 | 周末与工作日的使用场景不同，用户在线时长、注意力分配和互动意愿通常发生变化。 | Instagram 发布频率与时间研究；社交参与度比较分析；热度预测研究 | `@bandari2012pulse` `@toraman2022social` |

### 2.1 星期

星期变量是最经典的时间上下文之一。仓库 summary 中的 `Feature Construction for Posts and Users Combined with LightGBM for Social Media Popularity Prediction` 已经把 `week in year` 和 `day` 作为显式特征，而新闻与微博热度预测研究也普遍说明，发布时间的周期性会影响后续传播表现。对本论文而言，保留星期特征的意义不只是“记录发布时间”，而是在建模平台日常节律对注意力分配的影响 [@bandari2012pulse; @gao2014effective; @he2019feature]。

### 2.2 上午 / 时段

时段特征能够进一步细化星期之外的日内节律。早晚高峰、午间碎片化浏览、夜间低活跃窗口，都会影响内容在首轮曝光时获得的互动机会。仓库 summary 记录的 `hour` 与 Instagram 参与度研究中的“特定时间点发布更容易获得更高互动”是同一类证据：时间不是背景噪声，而是传播过程中的关键外部条件 [@bandari2012pulse; @he2019feature]。

### 2.3 周末

周末变量不只是星期的派生项，它常常对应更不稳定但更高弹性的在线行为模式。Instagram 参与度研究把发布频率与发布时间同时纳入考察，也提示周末与工作日的活跃机制可能不同。对社交媒体热度预测而言，周末特征可视为“受众可用注意力”变化的粗粒度代理，适合与 weekday、hour 一起构成时间上下文 [@bandari2012pulse; @toraman2022social]。

## 3. 可直接整合进论文的短段落

### 3.1 Stat 段落

`Stat` 组特征主要用于刻画帖子文本的表层统计属性，包括长度与复杂度、标点与强调性表达、话题标签与外部链接、@提及、数字与术语密度，以及词汇丰富度等。相关研究表明，这些轻量且可解释的维度在社交媒体热度预测和短文本特征工程中十分常见：一方面，标题长度、词数等统计量常被直接用作有效数值特征；另一方面，hashtag、URL、mention 以及标点外观信号也常被视为影响传播和参与度的重要文本线索 [@gao2014effective; @he2019feature; @hong2011predicting; @bao2013popularity; @sawhney2018computational; @toraman2022social]。因此，本文将这些变量归入 `Stat` 组，是为了在不依赖复杂语义模型的前提下，保留社交媒体短文本中最基础、最稳定的结构性信息。

### 3.2 Time 段落

`Time` 组特征用于描述帖子发布时间所处的传播语境，包括星期、日内时段以及周末等周期性变量。既有社交媒体热度预测研究已经反复证明，发布时间并非中性背景，而是直接影响内容能否进入用户注意力窗口的重要因素；仓库 summary 中的相关文献条目也明确记录了 `hour`、`day`、`week in year` 等时间特征。基于此，本文将星期、上午/时段和周末纳入 `Time` 组，以刻画不同发布时间对后续曝光和互动的差异 [@bandari2012pulse; @gao2014effective; @he2019feature]。

## 4. 需要补 BibTeX 的条目建议

下面这些论文在仓库 `all_papers_summary.json` 里已经出现，并且和 Stat / Time 论证很贴合，但当前 `references/papers/thesis_references.bib` 或 `text_content_feature_extraction.bib` 里没有对应条目。它们适合后续补进 bib，但这次先不直接改。

1. `Feature Construction for Posts and Users Combined with LightGBM for Social Media Popularity Prediction`
   - 建议 citekey：`featureconstruction2019lightgbm`
   - 价值：summary 已明确记载 `title characters count`、`week in year`、`day`、`hour`、`tag embedding`，是 Time / Stat 的直接证据。

2. `The Effect of Posting Frequency and Time on Instagram Engagement`
   - 建议 citekey：`instagrampostingtimeengagement`
   - 价值：可直接支撑“发布时间和时段会影响互动/参与度”的论断。

3. `Optimizing Hashtag Usage for Instagram Influencers`
   - 建议 citekey：`optimizinghashtagusageinstagraminfluencers`
   - 价值：可补强 hashtag 作为传播入口与话题锚点的论证。

4. `Whom to mention: expand the diffusion of tweets by @ recommendation on micro-blogging systems`
   - 建议 citekey：`whomtomentionrecommendation`
   - 价值：可补强 @mention 与扩散路径之间的关系。

5. `Predicting Instagram Engagement with Decision Trees`
   - 建议 citekey：`predictinginstagramengagementdecisiontrees`
   - 价值：可作为补充性时间/文本/特征重要性分析文献。

如果后续要把这份草稿进一步压缩成论文正文，我建议优先保留 `@gao2014effective`、`@he2019feature`、`@hong2011predicting`、`@bandari2012pulse`、`@sawhney2018computational`、`@toraman2022social` 这几条主干引用，再按需要补上上面缺 bib 的条目。
