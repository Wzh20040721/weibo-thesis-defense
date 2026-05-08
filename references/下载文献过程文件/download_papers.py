#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文下载和分类脚本
- 从papers.json和papers (1).json读取论文信息
- 按score分类到不同文件夹
- 使用Semantic Scholar API下载PDF
"""

import json
import os
import requests
import time
from pathlib import Path
import urllib3

# 禁用SSL警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 基础路径
BASE_DIR = Path(r"d:/IntrestingProgrem/clawbot/workspace/wzh毕业论文/参考文献")
PAPERS_JSON = BASE_DIR / "papers.json"
PAPERS_1_JSON = BASE_DIR / "papers (1).json"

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

def load_papers(json_path):
    """加载JSON文件中的论文"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('papers', [])

def download_pdf(corpus_id, output_path, title=""):
    """通过Semantic Scholar API下载PDF"""
    # Semantic Scholar API endpoint
    api_url = f"https://api.semanticscholar.org/CorpusID:{corpus_id}"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    try:
        # 首先获取论文信息
        response = requests.get(api_url, headers=headers, timeout=30, verify=False)
        
        if response.status_code == 200:
            # 尝试从页面找到PDF链接
            # 检查是否有开放获取的PDF
            oa_url = f"https://api.semanticscholar.org/graph/v1/paper/CorpusID:{corpus_id}?fields=openAccessPdf"
            oa_response = requests.get(oa_url, headers=headers, timeout=30, verify=False)
            
            if oa_response.status_code == 200:
                oa_data = oa_response.json()
                pdf_url = oa_data.get('data', {}).get('openAccessPdf', {}).get('url')
                
                if pdf_url:
                    print(f"  找到开放获取PDF: {pdf_url}")
                    pdf_response = requests.get(pdf_url, headers=headers, timeout=60, verify=False)
                    
                    if pdf_response.status_code == 200 and len(pdf_response.content) > 1000:
                        with open(output_path, 'wb') as f:
                            f.write(pdf_response.content)
                        print(f"  ✓ 下载成功: {output_path.name}")
                        return True
            
            # 如果没有开放获取，尝试arXiv
            arxiv_url = f"https://arxiv.org/abs/{corpus_id}"
            print(f"  尝试其他来源...")
            
        print(f"  ✗ 无法下载: {title[:50]}...")
        return False
        
    except Exception as e:
        print(f"  ✗ 下载失败: {str(e)[:50]}")
        return False

def download_from_url(url, output_path, title=""):
    """从URL直接下载"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=60, verify=False)
        if response.status_code == 200 and len(response.content) > 1000:
            with open(output_path, 'wb') as f:
                f.write(response.content)
            print(f"  ✓ 下载成功: {output_path.name}")
            return True
    except Exception as e:
        pass
    return False

def main():
    # 创建分类文件夹
    for folder in SCORE_FOLDERS.values():
        folder.mkdir(exist_ok=True)
        print(f"创建文件夹: {folder}")
    
    # 加载所有论文
    all_papers = []
    
    if PAPERS_JSON.exists():
        papers = load_papers(PAPERS_JSON)
        print(f"从 papers.json 加载 {len(papers)} 篇论文")
        all_papers.extend(papers)
    
    if PAPERS_1_JSON.exists():
        papers = load_papers(PAPERS_1_JSON)
        print(f"从 papers (1).json 加载 {len(papers)} 篇论文")
        all_papers.extend(papers)
    
    # 去重（基于corpusId）
    seen_ids = set()
    unique_papers = []
    for paper in all_papers:
        corpus_id = paper.get('corpusId')
        if corpus_id and corpus_id not in seen_ids:
            seen_ids.add(corpus_id)
            unique_papers.append(paper)
    
    print(f"\n共 {len(unique_papers)} 篇唯一论文需要下载")
    
    # 统计各分数段数量
    score_counts = {"0.9+": 0, "0.8-0.9": 0, "0.5-0.8": 0, "below_0.5": 0}
    for paper in unique_papers:
        score = paper.get('score', 0)
        if score >= 0.9:
            score_counts["0.9+"] += 1
        elif score >= 0.8:
            score_counts["0.8-0.9"] += 1
        elif score >= 0.5:
            score_counts["0.5-0.8"] += 1
        else:
            score_counts["below_0.5"] += 1
    
    print(f"\n分数分布:")
    print(f"  0.9+      : {score_counts['0.9+']} 篇")
    print(f"  0.8-0.9   : {score_counts['0.8-0.9']} 篇")
    print(f"  0.5-0.8   : {score_counts['0.5-0.8']} 篇")
    print(f"  below 0.5 : {score_counts['below_0.5']} 篇")
    
    # 下载论文
    success_count = 0
    fail_count = 0
    
    print("\n开始下载论文...")
    
    for i, paper in enumerate(unique_papers, 1):
        corpus_id = paper.get('corpusId')
        score = paper.get('score', 0)
        title = paper.get('title', 'Unknown')
        url = paper.get('url', '')
        
        if not corpus_id:
            continue
        
        # 确定目标文件夹
        folder = get_score_folder(score)
        filename = f"paper_{corpus_id}.pdf"
        output_path = folder / filename
        
        # 如果文件已存在，跳过
        if output_path.exists():
            print(f"[{i}/{len(unique_papers)}] 已存在: {filename}")
            success_count += 1
            continue
        
        print(f"[{i}/{len(unique_papers)}] 下载: {title[:40]}...")
        
        # 尝试从URL下载
        downloaded = False
        if url and 'arxiv.org' in url:
            # 从arXiv URL提取PDF链接
            if 'arxiv.org/abs/' in url:
                pdf_url = url.replace('/abs/', '/pdf/') + '.pdf'
            elif 'arxiv.org/pdf/' in url:
                pdf_url = url
            else:
                pdf_url = None
            
            if pdf_url:
                downloaded = download_from_url(pdf_url, output_path, title)
        
        # 如果URL下载失败，尝试API
        if not downloaded:
            downloaded = download_pdf(corpus_id, output_path, title)
        
        if downloaded:
            success_count += 1
        else:
            fail_count += 1
        
        # 避免请求过快
        time.sleep(1)
    
    print(f"\n下载完成!")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")
    print(f"\n文件保存在:")
    for name, folder in SCORE_FOLDERS.items():
        files = list(folder.glob("*.pdf"))
        print(f"  {name}: {len(files)} 个文件")

if __name__ == "__main__":
    main()
