#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文下载脚本 - 下载缺失的论文PDF
使用多种方法尝试下载
"""

import json
import os
import requests
import time
from pathlib import Path
import urllib3
import re

# 禁用SSL警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 基础路径
BASE_DIR = Path(r"d:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/参考文献")
MISSING_FILE = BASE_DIR / "missing_papers.json"

# 分类文件夹
SCORE_FOLDERS = {
    "score_0.9+": BASE_DIR / "papers_score_0.9+",
    "score_0.8-0.9": BASE_DIR / "papers_score_0.8-0.9", 
    "score_0.5-0.8": BASE_DIR / "papers_score_0.5-0.8",
    "score_below_0.5": BASE_DIR / "papers_score_below_0.5"
}

def get_score_folder(score):
    """根据分数返回对应文件夹"""
    if score >= 0.9:
        return SCORE_FOLDERS["score_0.9+"]
    elif score >= 0.8:
        return SCORE_FOLDERS["score_0.8-0.9"]
    elif score >= 0.5:
        return SCORE_FOLDERS["score_0.5-0.8"]
    else:
        return SCORE_FOLDERS["score_below_0.5"]

def load_missing_papers():
    """加载缺失论文列表"""
    with open(MISSING_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def download_from_url(url, output_path, headers=None):
    """从URL下载文件"""
    if headers is None:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
    
    try:
        response = requests.get(url, headers=headers, timeout=60, verify=False, stream=True)
        if response.status_code == 200:
            content = response.content
            # 检查是否是有效的PDF（至少10KB）
            if len(content) > 10000:
                with open(output_path, 'wb') as f:
                    f.write(content)
                return True
    except Exception as e:
        print(f"    下载错误: {str(e)[:50]}")
    return False

def get_semantic_scholar_pdf_url(corpus_id):
    """通过Semantic Scholar API获取PDF URL"""
    try:
        # 使用公开API获取开放获取PDF
        api_url = f"https://api.semanticscholar.org/graph/v1/paper/CorpusID:{corpus_id}?fields=openAccessPdf,url"
        headers = {'User-Agent': 'Mozilla/5.0'}
        
        response = requests.get(api_url, headers=headers, timeout=30, verify=False)
        if response.status_code == 200:
            data = response.json()
            pdf_info = data.get('openAccessPdf', {})
            if pdf_info:
                return pdf_info.get('url')
    except Exception as e:
        pass
    return None

def try_arxiv(corpus_id, title):
    """尝试从arXiv下载"""
    # 常见的arXiv ID格式
    arxiv_patterns = [
        r'arxiv\.org/abs/(\d+\.\d+)',
        r'arxiv\.org/pdf/(\d+\.\d+)',
        r'(\d{4}\.\d{4,5})',
    ]
    
    # 尝试通过标题搜索arXiv
    return None

def download_paper(paper, index, total):
    """下载单篇论文"""
    corpus_id = paper.get('corpusId')
    score = paper.get('score', 0)
    title = paper.get('title', '')
    
    print(f"\n[{index}/{total}] 下载: {title[:50]}...")
    print(f"    CorpusID: {corpus_id}, Score: {score:.3f}")
    
    # 确定保存路径
    folder = get_score_folder(score)
    filename = f"paper_{corpus_id}.pdf"
    output_path = folder / filename
    
    # 如果已存在则跳过
    if output_path.exists():
        print(f"    ✓ 已存在")
        return True
    
    # 方法1: 尝试Semantic Scholar API
    print(f"    尝试 Semantic Scholar API...")
    pdf_url = get_semantic_scholar_pdf_url(corpus_id)
    
    if pdf_url:
        print(f"    找到PDF: {pdf_url[:60]}...")
        if download_from_url(pdf_url, output_path):
            print(f"    ✓ 下载成功: {filename}")
            return True
    
    # 方法2: 尝试Semantic Scholar直接链接
    print(f"    尝试直接链接...")
    direct_urls = [
        f"https://www.semanticscholar.org/paper/{corpus_id}/pdf",
        f"https://pdfs.semanticscholar.org/{str(corpus_id)[:4]}/{str(corpus_id)[4:8]}/{corpus_id}.pdf",
    ]
    
    for url in direct_urls:
        if download_from_url(url, output_path):
            print(f"    ✓ 下载成功: {filename}")
            return True
    
    print(f"    ✗ 无法下载")
    return False

def generate_download_links():
    """生成下载链接列表供手动下载"""
    papers = load_missing_papers()
    
    links_file = BASE_DIR / "download_links.txt"
    with open(links_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("缺失论文下载链接列表\n")
        f.write("=" * 80 + "\n\n")
        
        for i, paper in enumerate(papers, 1):
            corpus_id = paper.get('corpusId')
            score = paper.get('score', 0)
            title = paper.get('title', '')
            
            f.write(f"\n{i}. {title}\n")
            f.write(f"   CorpusID: {corpus_id}\n")
            f.write(f"   Score: {score:.3f}\n")
            f.write(f"   Semantic Scholar: https://www.semanticscholar.org/paper/CorpusID:{corpus_id}\n")
            f.write(f"   API: https://api.semanticscholar.org/graph/v1/paper/CorpusID:{corpus_id}?fields=openAccessPdf\n")
            
            # 确定目标文件夹
            if score >= 0.9:
                folder = "papers_score_0.9+"
            elif score >= 0.8:
                folder = "papers_score_0.8-0.9"
            elif score >= 0.5:
                folder = "papers_score_0.5-0.8"
            else:
                folder = "papers_score_below_0.5"
            
            f.write(f"   保存为: {folder}/paper_{corpus_id}.pdf\n")
    
    print(f"\n下载链接列表已保存到: {links_file}")

def main():
    # 创建分类文件夹
    for folder in SCORE_FOLDERS.values():
        folder.mkdir(exist_ok=True)
    
    # 加载缺失论文
    papers = load_missing_papers()
    print(f"共 {len(papers)} 篇论文需要下载\n")
    
    # 统计
    success_count = 0
    fail_count = 0
    failed_papers = []
    
    # 下载论文
    for i, paper in enumerate(papers, 1):
        if download_paper(paper, i, len(papers)):
            success_count += 1
        else:
            fail_count += 1
            failed_papers.append(paper)
        
        # 避免请求过快
        time.sleep(2)
    
    # 更新缺失论文列表
    if failed_papers:
        with open(MISSING_FILE, 'w', encoding='utf-8') as f:
            json.dump(failed_papers, f, ensure_ascii=False, indent=2)
        print(f"\n剩余 {len(failed_papers)} 篇论文仍无法下载")
    
    # 生成下载链接列表
    generate_download_links()
    
    print(f"\n下载完成!")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")
    print(f"\n各文件夹内容:")
    for name, folder in SCORE_FOLDERS.items():
        files = list(folder.glob("*.pdf"))
        print(f"  {name}: {len(files)} 个文件")

if __name__ == "__main__":
    main()
