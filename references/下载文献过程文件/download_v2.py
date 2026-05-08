#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文下载脚本 - 直接使用JSON中的原始URL下载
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

def convert_to_pdf_url(url):
    """将各种URL转换为PDF下载链接"""
    if not url:
        return None
    
    # arXiv PDF链接
    if 'arxiv.org/abs/' in url:
        # https://arxiv.org/abs/2112.12191 -> https://arxiv.org/pdf/2112.12191.pdf
        paper_id = url.split('/abs/')[-1]
        return f"https://arxiv.org/pdf/{paper_id}.pdf"
    
    if 'arxiv.org/pdf/' in url:
        if not url.endswith('.pdf'):
            return url + '.pdf'
        return url
    
    # Semantic Scholar API格式
    if 'api.semanticscholar.org/CorpusId:' in url:
        corpus_id = url.split('CorpusId:')[-1]
        return f"https://www.semanticscholar.org/paper/CorpusID:{corpus_id}"
    
    # ACM DL
    if 'dl.acm.org/citation.cfm?id=' in url:
        paper_id = url.split('id=')[-1]
        return f"https://dl.acm.org/doi/pdf/{paper_id}"
    
    # IEEE Xplore
    if 'ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=' in url:
        arnumber = url.split('arnumber=')[-1]
        return f"https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber={arnumber}"
    
    # DOI链接
    if 'doi.org/' in url:
        return url
    
    # 已经是PDF的直接返回
    if url.endswith('.pdf'):
        return url
    
    return url

def download_from_url(url, output_path, title=""):
    """从URL下载文件"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'application/pdf,*/*',
        'Accept-Language': 'en-US,en;q=0.9',
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=60, verify=False, stream=True, allow_redirects=True)
        
        # 检查是否是PDF
        content_type = response.headers.get('Content-Type', '')
        
        if response.status_code == 200:
            content = response.content
            
            # 检查PDF文件头
            is_pdf = content[:4] == b'%PDF' or 'pdf' in content_type.lower()
            
            if is_pdf and len(content) > 5000:
                with open(output_path, 'wb') as f:
                    f.write(content)
                return True
            else:
                # 可能是HTML页面，尝试从页面提取PDF链接
                if b'pdf' in content.lower()[:5000]:
                    # 尝试提取PDF链接
                    html_text = content.decode('utf-8', errors='ignore')
                    # 查找PDF链接
                    pdf_patterns = [
                        r'href=["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'content=["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'"pdfUrl"\s*:\s*"([^"]+)"',
                        r'"pdf"\s*:\s*"([^"]+)"',
                    ]
                    for pattern in pdf_patterns:
                        matches = re.findall(pattern, html_text, re.IGNORECASE)
                        for match in matches:
                            if match.startswith('http'):
                                print(f"    发现PDF链接: {match[:60]}...")
                                pdf_resp = requests.get(match, headers=headers, timeout=60, verify=False)
                                if pdf_resp.status_code == 200 and pdf_resp.content[:4] == b'%PDF':
                                    with open(output_path, 'wb') as f:
                                        f.write(pdf_resp.content)
                                    return True
    except Exception as e:
        print(f"    下载错误: {str(e)[:60]}")
    return False

def main():
    # 创建分类文件夹
    for folder in SCORE_FOLDERS.values():
        folder.mkdir(exist_ok=True)
    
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
    
    print(f"\n共 {len(unique_papers)} 篇唯一论文")
    
    # 按分数排序（先下载高分论文）
    unique_papers.sort(key=lambda x: x.get('score', 0), reverse=True)
    
    # 统计
    success_count = 0
    skip_count = 0
    fail_count = 0
    failed_papers = []
    
    print("\n开始下载论文...")
    
    for i, paper in enumerate(unique_papers, 1):
        corpus_id = paper.get('corpusId')
        score = paper.get('score', 0)
        title = paper.get('title', '')
        original_url = paper.get('url', '')
        
        if not corpus_id:
            continue
        
        # 确定目标文件夹
        folder = get_score_folder(score)
        filename = f"paper_{corpus_id}.pdf"
        output_path = folder / filename
        
        # 如果文件已存在，跳过
        if output_path.exists() and output_path.stat().st_size > 5000:
            print(f"[{i}/{len(unique_papers)}] ✓ 已存在: {title[:40]}...")
            skip_count += 1
            continue
        
        print(f"\n[{i}/{len(unique_papers)}] Score: {score:.3f}")
        print(f"    标题: {title[:50]}...")
        print(f"    原始URL: {original_url}")
        
        # 转换URL
        pdf_url = convert_to_pdf_url(original_url)
        print(f"    下载链接: {pdf_url}")
        
        if pdf_url:
            if download_from_url(pdf_url, output_path, title):
                print(f"    ✓ 下载成功: {filename}")
                success_count += 1
                time.sleep(2)  # 避免请求过快
                continue
        
        print(f"    ✗ 下载失败")
        fail_count += 1
        failed_papers.append({
            'corpusId': corpus_id,
            'score': score,
            'title': title,
            'url': original_url
        })
        time.sleep(1)
    
    # 保存失败列表
    if failed_papers:
        failed_file = BASE_DIR / "failed_downloads.json"
        with open(failed_file, 'w', encoding='utf-8') as f:
            json.dump(failed_papers, f, ensure_ascii=False, indent=2)
        print(f"\n失败列表已保存: {failed_file}")
    
    print(f"\n下载完成!")
    print(f"  成功下载: {success_count}")
    print(f"  已存在跳过: {skip_count}")
    print(f"  下载失败: {fail_count}")
    
    print(f"\n各文件夹内容:")
    for name, folder in SCORE_FOLDERS.items():
        files = list(folder.glob("*.pdf"))
        print(f"  {name}: {len(files)} 个文件")

if __name__ == "__main__":
    main()
