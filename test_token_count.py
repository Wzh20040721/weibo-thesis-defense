import pandas as pd
import jieba
from collections import Counter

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
    "O", "O网页链接", "网页链接",
}

TFIDF_QUERY_KEYWORD_STOPWORDS = {"人工智能", "AI", "ai"}

def _is_non_cjk_token_simple(token):
    has_chinese = any('\u4e00' <= c <= '\u9fff' for c in token)
    has_english = any(c.isalpha() and c.isascii() for c in token)
    has_number = any(c.isdigit() for c in token)
    return not (has_chinese or has_english or has_number)

def tokenize(t):
    tokens = jieba.lcut(t)
    filtered = []
    for x in tokens:
        if not x:
            continue
        if x.lower() in LOW_VALUE_TOKEN_SET or x in LOW_VALUE_TOKEN_SET:
            continue
        if x in TFIDF_QUERY_KEYWORD_STOPWORDS or x.lower() in TFIDF_QUERY_KEYWORD_STOPWORDS:
            continue
        if len(x) == 1 and not x.isalnum():
            continue
        if len(x) == 1 and x in "。，、；：？！……——～.,;:?!\"'（）【】[]{}()<>/\\@#$%^&*+=|_-~":
            continue
        if _is_non_cjk_token_simple(x):
            continue
        filtered.append(x)
    joined = " ".join(filtered)
    while "  " in joined:
        joined = joined.replace("  ", " ")
    return joined.strip()

df = pd.read_csv('d:/LearningResources/毕业论文/data/cleaned/test_100.csv')

all_tokens = []
doc_count = Counter()
for text in df['content_all'].fillna('').astype(str):
    tokenized = tokenize(text)
    tokens = tokenized.split() if tokenized else []
    all_tokens.extend(tokens)
    for t in set(tokens):
        doc_count[t] += 1

print(f"总token数: {len(all_tokens)}")
print(f"不同词数: {len(set(all_tokens))}")
print(f"出现在>=2个文档的词数: {sum(1 for w, c in doc_count.items() if c >= 2)}")

print("\n出现频率最高的20个词:")
for word, count in Counter(all_tokens).most_common(20):
    docs = doc_count[word]
    print(f"  {word:15s}: {count:3d}次, 出现在{docs}个文档")
