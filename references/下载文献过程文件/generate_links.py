#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成论文下载链接列表和HTML页面
"""

import json
from pathlib import Path

# 基础路径
BASE_DIR = Path(r"d:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/参考文献")
MISSING_FILE = BASE_DIR / "missing_papers.json"

def main():
    # 加载缺失论文
    with open(MISSING_FILE, 'r', encoding='utf-8') as f:
        papers = json.load(f)
    
    print(f"共 {len(papers)} 篇论文需要下载\n")
    
    # 生成文本列表
    txt_file = BASE_DIR / "download_links.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("缺失论文下载链接列表 - 共 {} 篇\n".format(len(papers)))
        f.write("=" * 100 + "\n\n")
        f.write("使用方法:\n")
        f.write("1. 访问 Semantic Scholar 链接\n")
        f.write("2. 点击页面上的 'View PDF' 或 'Download PDF' 按钮\n")
        f.write("3. 保存文件到对应文件夹，命名为 paper_{{corpusId}}.pdf\n\n")
        f.write("-" * 100 + "\n\n")
        
        for i, paper in enumerate(papers, 1):
            corpus_id = paper.get('corpusId')
            score = paper.get('score', 0)
            title = paper.get('title', '')
            
            # 确定目标文件夹
            if score >= 0.9:
                folder = "papers_score_0.9+"
            elif score >= 0.8:
                folder = "papers_score_0.8-0.9"
            elif score >= 0.5:
                folder = "papers_score_0.5-0.8"
            else:
                folder = "papers_score_below_0.5"
            
            f.write(f"\n{i}. {title}\n")
            f.write(f"   CorpusID: {corpus_id}\n")
            f.write(f"   Score: {score:.4f}\n")
            f.write(f"   Semantic Scholar: https://www.semanticscholar.org/paper/CorpusID:{corpus_id}\n")
            f.write(f"   保存路径: {folder}/paper_{corpus_id}.pdf\n")
    
    print(f"文本列表已保存: {txt_file}")
    
    # 生成HTML页面
    html_file = BASE_DIR / "download_page.html"
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write('''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>缺失论文下载列表</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #f5f5f5; }
        h1 { color: #333; border-bottom: 2px solid #333; padding-bottom: 10px; }
        .stats { background: #fff; padding: 15px; border-radius: 5px; margin-bottom: 20px; }
        .stats span { margin-right: 20px; }
        .paper { background: #fff; padding: 15px; margin: 10px 0; border-radius: 5px; border-left: 4px solid #ccc; }
        .paper.score-09 { border-left-color: #e74c3c; }
        .paper.score-08 { border-left-color: #f39c12; }
        .paper.score-05 { border-left-color: #3498db; }
        .paper.score-low { border-left-color: #95a5a6; }
        .title { font-weight: bold; color: #333; margin-bottom: 5px; }
        .meta { color: #666; font-size: 0.9em; }
        .meta span { margin-right: 15px; }
        .links { margin-top: 10px; }
        .links a { 
            display: inline-block; 
            margin-right: 10px; 
            padding: 5px 15px; 
            background: #3498db; 
            color: #fff; 
            text-decoration: none; 
            border-radius: 3px;
            font-size: 0.9em;
        }
        .links a:hover { background: #2980b9; }
        .folder { 
            display: inline-block; 
            background: #ecf0f1; 
            padding: 2px 8px; 
            border-radius: 3px; 
            font-size: 0.85em;
        }
        .score-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 3px;
            font-size: 0.85em;
            font-weight: bold;
        }
        .score-09-badge { background: #e74c3c; color: #fff; }
        .score-08-badge { background: #f39c12; color: #fff; }
        .score-05-badge { background: #3498db; color: #fff; }
        .score-low-badge { background: #95a5a6; color: #fff; }
    </style>
</head>
<body>
    <h1>缺失论文下载列表</h1>
    <div class="stats">
        <strong>共 ''' + str(len(papers)) + ''' 篇论文需要下载</strong>
        <span style="color:#e74c3c;">● Score ≥ 0.9: ''' + str(len([p for p in papers if p['score'] >= 0.9])) + ''' 篇</span>
        <span style="color:#f39c12;">● 0.8 ≤ Score < 0.9: ''' + str(len([p for p in papers if 0.8 <= p['score'] < 0.9])) + ''' 篇</span>
        <span style="color:#3498db;">● 0.5 ≤ Score < 0.8: ''' + str(len([p for p in papers if 0.5 <= p['score'] < 0.8])) + ''' 篇</span>
        <span style="color:#95a5a6;">● Score < 0.5: ''' + str(len([p for p in papers if p['score'] < 0.5])) + ''' 篇</span>
    </div>
''')
        
        for i, paper in enumerate(papers, 1):
            corpus_id = paper.get('corpusId')
            score = paper.get('score', 0)
            title = paper.get('title', '')
            
            # 确定CSS类和文件夹
            if score >= 0.9:
                css_class = "score-09"
                badge_class = "score-09-badge"
                folder = "papers_score_0.9+"
            elif score >= 0.8:
                css_class = "score-08"
                badge_class = "score-08-badge"
                folder = "papers_score_0.8-0.9"
            elif score >= 0.5:
                css_class = "score-05"
                badge_class = "score-05-badge"
                folder = "papers_score_0.5-0.8"
            else:
                css_class = "score-low"
                badge_class = "score-low-badge"
                folder = "papers_score_below_0.5"
            
            f.write(f'''
    <div class="paper {css_class}">
        <div class="title">{i}. {title}</div>
        <div class="meta">
            <span class="score-badge {badge_class}">Score: {score:.4f}</span>
            <span>CorpusID: {corpus_id}</span>
            <span class="folder">保存: {folder}/paper_{corpus_id}.pdf</span>
        </div>
        <div class="links">
            <a href="https://www.semanticscholar.org/paper/CorpusID:{corpus_id}" target="_blank">Semantic Scholar</a>
            <a href="https://api.semanticscholar.org/graph/v1/paper/CorpusID:{corpus_id}?fields=openAccessPdf" target="_blank">API Info</a>
        </div>
    </div>
''')
        
        f.write('''
</body>
</html>
''')
    
    print(f"HTML页面已保存: {html_file}")
    
    # 按分数段分组生成URL列表
    for threshold in [0.9, 0.8, 0.5]:
        if threshold == 0.9:
            filtered = [p for p in papers if p['score'] >= 0.9]
            name = "score_0.9+"
        elif threshold == 0.8:
            filtered = [p for p in papers if 0.8 <= p['score'] < 0.9]
            name = "score_0.8-0.9"
        elif threshold == 0.5:
            filtered = [p for p in papers if 0.5 <= p['score'] < 0.8]
            name = "score_0.5-0.8"
        
        if filtered:
            list_file = BASE_DIR / f"urls_{name}.txt"
            with open(list_file, 'w', encoding='utf-8') as f:
                for p in filtered:
                    f.write(f"https://www.semanticscholar.org/paper/CorpusID:{p['corpusId']}\n")
            print(f"URL列表已保存: {list_file}")
    
    # 低于0.5的
    filtered = [p for p in papers if p['score'] < 0.5]
    if filtered:
        list_file = BASE_DIR / "urls_score_below_0.5.txt"
        with open(list_file, 'w', encoding='utf-8') as f:
            for p in filtered:
                f.write(f"https://www.semanticscholar.org/paper/CorpusID:{p['corpusId']}\n")
        print(f"URL列表已保存: {list_file}")
    
    print("\n完成！你可以:")
    print("1. 打开 download_page.html 使用浏览器批量访问")
    print("2. 使用 download_links.txt 查看详细信息")
    print("3. 使用 urls_*.txt 文件配合下载工具批量下载")

if __name__ == "__main__":
    main()
