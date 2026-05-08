#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文分类脚本 - 将现有PDF按分数分类移动
"""

import json
import os
import shutil
from pathlib import Path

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
    
    # 去重（基于corpusId）并建立corpusId到分数的映射
    corpus_to_score = {}
    corpus_to_title = {}
    for paper in all_papers:
        corpus_id = paper.get('corpusId')
        score = paper.get('score', 0)
        title = paper.get('title', '')
        if corpus_id:
            corpus_to_score[corpus_id] = score
            corpus_to_title[corpus_id] = title
    
    print(f"\n共 {len(corpus_to_score)} 篇唯一论文")
    
    # 查找现有的PDF文件
    existing_pdfs = list(BASE_DIR.glob("paper_*.pdf"))
    print(f"找到 {len(existing_pdfs)} 个现有PDF文件")
    
    # 统计
    moved_count = 0
    not_found_count = 0
    not_found_list = []
    
    # 移动文件
    for corpus_id, score in corpus_to_score.items():
        filename = f"paper_{corpus_id}.pdf"
        src_path = BASE_DIR / filename
        
        if src_path.exists():
            dest_folder = get_score_folder(score)
            dest_path = dest_folder / filename
            
            # 如果目标已存在则跳过
            if dest_path.exists():
                print(f"  已存在: {filename} -> {dest_folder.name}")
                moved_count += 1
                continue
            
            # 移动文件
            shutil.move(str(src_path), str(dest_path))
            print(f"  移动: {filename} -> {dest_folder.name} (score: {score:.3f})")
            moved_count += 1
        else:
            title = corpus_to_title.get(corpus_id, 'Unknown')
            not_found_list.append({
                'corpusId': corpus_id,
                'score': score,
                'title': title
            })
            not_found_count += 1
    
    # 保存缺失的论文列表
    if not_found_list:
        missing_file = BASE_DIR / "missing_papers.json"
        with open(missing_file, 'w', encoding='utf-8') as f:
            json.dump(not_found_list, f, ensure_ascii=False, indent=2)
        print(f"\n缺失 {not_found_count} 个PDF文件，列表已保存到 missing_papers.json")
    
    # 统计各文件夹的文件数
    print(f"\n分类完成!")
    print(f"  已移动/存在: {moved_count}")
    print(f"  缺失文件: {not_found_count}")
    print(f"\n各文件夹内容:")
    for name, folder in SCORE_FOLDERS.items():
        files = list(folder.glob("*.pdf"))
        print(f"  {name}: {len(files)} 个文件")

if __name__ == "__main__":
    main()
