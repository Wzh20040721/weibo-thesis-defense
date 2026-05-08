import pandas as pd
import jieba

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

def is_low_value_token(token):
    if not token:
        return True
    if token.lower() in LOW_VALUE_TOKEN_SET:
        return True
    if token in TFIDF_QUERY_KEYWORD_STOPWORDS:
        return True
    if len(token) == 1 and not token.isalnum():
        return True
    if len(token) == 1 and token in "。，、；：？！……——～.,;:?!\"'（）【】[]{}()<>/\\@#$%^&*+=|_-~":
        return True
    has_chinese = any('\u4e00' <= c <= '\u9fff' for c in token)
    has_english = any(c.isalpha() and c.isascii() for c in token)
    has_number = any(c.isdigit() for c in token)
    if has_chinese or has_english or has_number:
        return False
    return True

def tokenize_for_tfidf(text):
    tokens = jieba.lcut(text)
    filtered = [t for t in tokens if t and not is_low_value_token(t)]
    result = [t for t in filtered if t not in TFIDF_QUERY_KEYWORD_STOPWORDS and t.lower() not in TFIDF_QUERY_KEYWORD_STOPWORDS]
    joined = " ".join(result)
    while "  " in joined:
        joined = joined.replace("  ", " ")
    return joined.strip()

df = pd.read_csv('d:/LearningResources/毕业论文/data/cleaned/test_100.csv')

print("测试过滤效果:")
print("="*50)

test_tokens = ["的", "了", "在", "。", "，", "#", "【", "】", "人工智能", "AI", "abc", "123", "微生物"]
print("\n测试单个token是否被过滤:")
for t in test_tokens:
    result = "被过滤" if is_low_value_token(t) else "保留"
    print(f"  {repr(t):10s}: {result}")

print("\n" + "="*50)
print("实际文本分词测试:")
for i in range(2):
    text = df['content_all'].iloc[i]
    tokenized = tokenize_for_tfidf(text)
    print(f"\n原文: {text[:60]}...")
    print(f"分词: {tokenized[:60]}...")
