import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer

LOW_VALUE_TOKEN_SET = {
    "微博", "博文", "视频", "超话", "热搜", "话题", "网页链接", "链接",
    "全文", "展开", "发布", "转发", "评论", "点赞", "置顶", "分享",
    "直播", "推荐", "关注", "粉丝", "正文", "内容", "客户端", "来自",
    "今天", "今日", "刚刚", "刚才", "一下", "一个", "一些", "这个",
    "那个", "我们", "你们", "他们",
    "的", "了", "是", "在", "有", "和", "与", "或", "不", "也",
    "都", "就", "要", "会", "能", "可", "被", "把", "将", "对",
    "这", "那", "上", "下", "中", "里", "后", "前", "为", "到",
    "从", "当", "而", "却", "但", "而且", "因此", "所以", "因为",
    "如果", "虽然", "然而", "并且", "或者", "以及", "至于", "关于",
    "。", "，", "、", "；", "：", "？", "！", "……", "——", "～",
    ".", ",", ";", ":", "?", "!", '"', '"', ''', ''', "（", "）",
    "【", "】", "[", "]", "{", "}", "(", ")", "<", ">", "/", "\\",
    "@", "#", "$", "%", "^", "&", "*", "+", "=", "_", "|", "~",
}

TFIDF_QUERY_KEYWORD_STOPWORDS = {"人工智能", "AI", "ai"}

def _tokenize_for_tfidf(text):
    tokens = jieba.lcut(text)
    filtered = [t for t in tokens if t and t not in LOW_VALUE_TOKEN_SET]
    result = [t for t in filtered if t not in TFIDF_QUERY_KEYWORD_STOPWORDS and t.lower() not in TFIDF_QUERY_KEYWORD_STOPWORDS]
    return " ".join(result)

df = pd.read_csv('d:/LearningResources/毕业论文/data/cleaned/test_100.csv')
text = df['content_all'].fillna('').astype(str)
tokenized_text = text.map(_tokenize_for_tfidf)

print("分词后的文本样例:")
for i in range(3):
    print(f"原文: {df['content_all'].iloc[i][:50]}...")
    print(f"分词: {tokenized_text.iloc[i][:50]}...")
    print()

vectorizer = TfidfVectorizer(
    tokenizer=lambda x: x.split(),
    token_pattern=None,
    lowercase=False,
    ngram_range=(1, 2),
    max_features=1000,
    min_df=2,
    max_df=0.9,
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=True,
)

vectorizer.fit(tokenized_text)
names = vectorizer.get_feature_names_out()

print(f"\n词汇表大小: {len(names)}")
print(f"\n特征名 (前20个):")
for i, name in enumerate(names[:20]):
    print(f"  {i+1}. {name}")
