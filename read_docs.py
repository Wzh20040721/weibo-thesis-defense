#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取docx文档内容
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from docx import Document
import os
import pandas as pd

def read_docx(file_path):
    """读取docx文件内容，包括表格"""
    doc = Document(file_path)
    full_text = []

    # 读取普通段落
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)

    # 读取表格内容
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    row_text.append(cell_text)
            if row_text:
                full_text.append(' | '.join(row_text))

    return '\n'.join(full_text)

# 读取开题报告
print("=" * 80)
print("开题报告内容:")
print("=" * 80)
kaiti_path = "D:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/方案/王智浩开题报告.docx"
kaiti_content = read_docx(kaiti_path)
print(kaiti_content)
print()

# 读取任务书
print("=" * 80)
print("任务书内容:")
print("=" * 80)
renwu_path = "D:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/方案/王智浩任务书.docx"
renwu_content = read_docx(renwu_path)
print(renwu_content)
print()

# 读取情感分析结果说明
print("=" * 80)
print("微博日度情感分析结果分析:")
print("=" * 80)
sentiment_path = "D:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/数据/中文微博情感分析结果/中文微博日度情感分析结果/微博日度情感分析结果分析.txt"
with open(sentiment_path, 'r', encoding='utf-8') as f:
    print(f.read())
print()

# 查看一个微博数据文件的结构
print("=" * 80)
print("微博数据结构示例(第一条):")
print("=" * 80)
import pandas as pd
data_dir = "D:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/数据"
sample_file = os.path.join(data_dir, "weibo_posts_人工智能_20120101_20120216.csv")
df_sample = pd.read_csv(sample_file, nrows=1)
print("列名:", df_sample.columns.tolist())
print("数据类型:")
print(df_sample.dtypes)
print()

# 查看情感分析结果的结构
print("=" * 80)
print("情感分析结果数据结构示例(第一条):")
print("=" * 80)
sentiment_sample = os.path.join(data_dir, "中文微博情感分析结果/中文微博日度情感分析结果/日度情感分析_中文情感结果（weibo_posts_人工智能_20120101_20120216）.csv")
df_sentiment = pd.read_csv(sentiment_sample, nrows=1)
print("列名:", df_sentiment.columns.tolist())
print("数据类型:")
print(df_sentiment.dtypes)
print()
print("数据内容示例:")
print(df_sentiment)
