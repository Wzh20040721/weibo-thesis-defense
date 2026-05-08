import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

# =========================
# 配置区
# =========================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b-instruct-q4_0"   # 改成你本地已有模型
REQUEST_TIMEOUT = 600

BASE_DIR = Path(r"D:\IntrestingProgrem\clawbot\workspace\wzh毕业论文\参考文献")

MD_DIRS = [
    BASE_DIR / "papers_score_0.5-0.8" / "md",
    BASE_DIR / "papers_score_0.8-0.9" / "md",
    BASE_DIR / "papers_score_0.9+" / "md",
    BASE_DIR / "papers_score_below_0.5" / "md",
]

OUTPUT_JSON_PATH = BASE_DIR / "all_papers_summary.json"

CHUNK_SIZE = 12000
CHUNK_OVERLAP = 1000

# 已经处理过的 paper_id 是否跳过
SKIP_EXISTING_IN_OUTPUT = True


# =========================
# JSON Schema
# =========================

FINAL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "paper_id",
        "title",
        "abstract",
        "paper_type",
        "review_articles",
        "research_main_model",
        "keywords",
        "conclusion"
    ],
    "properties": {
        "paper_id": {"type": "string"},
        "title": {"type": "string"},
        "abstract": {"type": "string"},
        "paper_type": {
            "type": "string",
            "enum": ["综述", "研究"]
        },
        "review_articles": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["article_name", "what_it_did", "result"],
                "properties": {
                    "article_name": {"type": "string"},
                    "what_it_did": {"type": "string"},
                    "result": {"type": "string"}
                }
            }
        },
        "research_main_model": {
            "type": "object",
            "required": ["model_name", "what_it_did", "result"],
            "properties": {
                "model_name": {"type": "string"},
                "what_it_did": {"type": "string"},
                "result": {"type": "string"}
            }
        },
        "keywords": {
            "type": "array",
            "items": {"type": "string"}
        },
        "conclusion": {"type": "string"}
    }
}

CHUNK_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "chunk_title_candidates",
        "chunk_abstract_candidates",
        "paper_type_guess",
        "review_articles",
        "research_main_model_candidates",
        "keywords",
        "important_findings"
    ],
    "properties": {
        "chunk_title_candidates": {
            "type": "array",
            "items": {"type": "string"}
        },
        "chunk_abstract_candidates": {
            "type": "array",
            "items": {"type": "string"}
        },
        "paper_type_guess": {
            "type": "string",
            "enum": ["综述", "研究", "不确定"]
        },
        "review_articles": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["article_name", "what_it_did", "result"],
                "properties": {
                    "article_name": {"type": "string"},
                    "what_it_did": {"type": "string"},
                    "result": {"type": "string"}
                }
            }
        },
        "research_main_model_candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["model_name", "what_it_did", "result"],
                "properties": {
                    "model_name": {"type": "string"},
                    "what_it_did": {"type": "string"},
                    "result": {"type": "string"}
                }
            }
        },
        "keywords": {
            "type": "array",
            "items": {"type": "string"}
        },
        "important_findings": {
            "type": "array",
            "items": {"type": "string"}
        }
    }
}


# =========================
# 工具函数
# =========================

def extract_paper_id(file_name: str) -> str:
    matches = re.findall(r"\d+", file_name)
    return matches[-1] if matches else ""


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def safe_json_loads(s: str) -> Dict[str, Any]:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"```$", "", s).strip()
    return json.loads(s)


def call_ollama_json(
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema: Dict[str, Any],
    temperature: float = 0.1,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "system": system_prompt,
        "prompt": user_prompt,
        "format": schema,
        "options": {
            "temperature": temperature,
        },
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()

    if "response" not in data:
        raise RuntimeError(f"Ollama 返回异常: {data}")

    return safe_json_loads(data["response"])


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()


def merge_review_articles(chunks_data: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    merged: Dict[str, Dict[str, str]] = {}

    for item in chunks_data:
        for article in item.get("review_articles", []):
            raw_name = (article.get("article_name") or "").strip()
            if not raw_name:
                continue

            key = normalize_name(raw_name)
            if key not in merged:
                merged[key] = {
                    "article_name": raw_name,
                    "what_it_did": (article.get("what_it_did") or "").strip(),
                    "result": (article.get("result") or "").strip(),
                }
            else:
                if not merged[key]["what_it_did"] and article.get("what_it_did"):
                    merged[key]["what_it_did"] = article["what_it_did"].strip()
                if not merged[key]["result"] and article.get("result"):
                    merged[key]["result"] = article["result"].strip()

    return list(merged.values())


def pick_paper_type(chunks_data: List[Dict[str, Any]]) -> str:
    counts = {"综述": 0, "研究": 0}
    for item in chunks_data:
        guess = item.get("paper_type_guess", "")
        if guess in counts:
            counts[guess] += 1
    return "综述" if counts["综述"] > counts["研究"] else "研究"


def pick_best_title(chunks_data: List[Dict[str, Any]], fallback_name: str) -> str:
    counter: Dict[str, int] = {}
    for item in chunks_data:
        for title in item.get("chunk_title_candidates", []):
            title = re.sub(r"\s+", " ", title).strip()
            if len(title) >= 6:
                counter[title] = counter.get(title, 0) + 1

    if counter:
        return sorted(counter.items(), key=lambda x: (-x[1], -len(x[0])))[0][0]
    return fallback_name


def pick_best_abstract(chunks_data: List[Dict[str, Any]]) -> str:
    candidates = []
    for item in chunks_data:
        candidates.extend(item.get("chunk_abstract_candidates", []))

    candidates = [re.sub(r"\s+", " ", x).strip() for x in candidates if x and len(x.strip()) > 30]
    if not candidates:
        return ""

    candidates.sort(key=len, reverse=True)
    return candidates[0]


def pick_keywords(chunks_data: List[Dict[str, Any]], max_keywords: int = 12) -> List[str]:
    seen = set()
    result = []

    for item in chunks_data:
        for kw in item.get("keywords", []):
            kw2 = re.sub(r"\s+", " ", kw).strip()
            if not kw2:
                continue
            key = kw2.lower()
            if key not in seen:
                seen.add(key)
                result.append(kw2)
            if len(result) >= max_keywords:
                return result

    return result


def pick_best_research_model(chunks_data: List[Dict[str, Any]]) -> Dict[str, str]:
    candidates = []

    for item in chunks_data:
        for model in item.get("research_main_model_candidates", []):
            model_name = (model.get("model_name") or "").strip()
            what_it_did = (model.get("what_it_did") or "").strip()
            result = (model.get("result") or "").strip()

            score = 0
            if model_name:
                score += 3
            score += min(len(what_it_did) // 30, 3)
            score += min(len(result) // 30, 3)

            candidates.append((score, {
                "model_name": model_name,
                "what_it_did": what_it_did,
                "result": result
            }))

    if not candidates:
        return {
            "model_name": "",
            "what_it_did": "",
            "result": ""
        }

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def build_chunk_prompt(file_name: str, chunk_index: int, total_chunks: int, text_chunk: str) -> str:
    return f"""
你现在要分析一篇论文 Markdown 文档的其中一个片段。

文件名：{file_name}
当前片段：{chunk_index}/{total_chunks}

请只基于这个片段提取信息，并严格返回 JSON。
要求：
1. 如果能看出论文题目，放到 chunk_title_candidates。
2. 如果能看出摘要或摘要内容，放到 chunk_abstract_candidates。
3. 判断这篇论文更像“综述”还是“研究”：
   - 综述：整理已有工作、比较多个方法、多篇文章。
   - 研究：提出自己的模型、方法、实验。
4. 如果是综述，请尽可能提取片段中提到的具体文章，以及“做了什么、结果如何”。
5. 如果是研究，请尽可能提取本文主力模型候选，以及“做了什么、结果如何”。
6. 不要编造，没有就留空数组或空字符串。
7. 输出必须是合法 JSON。

论文片段如下：
{text_chunk}
""".strip()


def build_final_prompt(file_name: str, paper_id: str, aggregated: Dict[str, Any]) -> str:
    return f"""
你现在要根据已经分块分析好的结果，生成这篇论文的最终结构化总结。
文件名：{file_name}

要求：
1. 必须返回合法 JSON。
2. paper_id 使用文件名中的数字：{paper_id}
3. paper_type 只能是“综述”或“研究”。
4. 若 paper_type = “综述”：
   - review_articles 尽量完整
   - research_main_model 允许为空对象，但字段要存在
5. 若 paper_type = “研究”：
   - research_main_model 尽量完整
   - review_articles 可以为空数组
6. 不要臆造文中没有的具体数值或论文名。
7. 标题和摘要尽量从内容中提取；如果原文不是标准摘要，可以用简洁中文概括。

以下是聚合后的片段分析结果：
{json.dumps(aggregated, ensure_ascii=False, indent=2)}
""".strip()


def load_existing_output(output_path: Path) -> List[Dict[str, Any]]:
    if not output_path.exists():
        return []

    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        print("⚠️ 现有输出文件不是 list，将忽略旧内容。")
        return []
    except Exception as e:
        print(f"⚠️ 读取现有输出文件失败，将忽略旧内容: {e}")
        return []


def summarize_one_md(md_path: Path) -> Optional[Dict[str, Any]]:
    text = read_text(md_path)
    if not text.strip():
        print(f"⚠️ 空文件，跳过: {md_path.name}")
        return None

    paper_id = extract_paper_id(md_path.stem)
    chunks = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    if not chunks:
        print(f"⚠️ 分块为空，跳过: {md_path.name}")
        return None

    print(f"   分块数: {len(chunks)}")

    system_prompt = (
        "你是一个严谨的学术文献信息抽取助手。"
        "你只能依据给定文本提取信息，禁止编造。"
        "输出必须严格符合 JSON Schema。"
    )

    chunk_results: List[Dict[str, Any]] = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"   -> 分析分块 {i}/{len(chunks)}")
        user_prompt = build_chunk_prompt(md_path.name, i, len(chunks), chunk)
        result = call_ollama_json(
            model=MODEL_NAME,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=CHUNK_SCHEMA,
            temperature=0.1,
        )
        chunk_results.append(result)

    aggregated = {
        "paper_id": paper_id,
        "title_hint": pick_best_title(chunk_results, md_path.stem),
        "abstract_hint": pick_best_abstract(chunk_results),
        "paper_type_hint": pick_paper_type(chunk_results),
        "review_articles_hint": merge_review_articles(chunk_results),
        "research_main_model_hint": pick_best_research_model(chunk_results),
        "keywords_hint": pick_keywords(chunk_results),
        "chunk_results": chunk_results,
    }

    final_system_prompt = (
        "你是一个严谨的学术文献总结助手。"
        "你只能根据已提供的信息整合输出，禁止凭空补造。"
        "输出必须严格符合 JSON Schema。"
    )

    final_prompt = build_final_prompt(md_path.name, paper_id, aggregated)

    final_result = call_ollama_json(
        model=MODEL_NAME,
        system_prompt=final_system_prompt,
        user_prompt=final_prompt,
        schema=FINAL_SCHEMA,
        temperature=0.1,
    )

    final_result["paper_id"] = paper_id

    if "paper_type" not in final_result or final_result["paper_type"] not in ("综述", "研究"):
        final_result["paper_type"] = aggregated["paper_type_hint"]

    if "review_articles" not in final_result or not isinstance(final_result["review_articles"], list):
        final_result["review_articles"] = aggregated["review_articles_hint"]

    if "research_main_model" not in final_result or not isinstance(final_result["research_main_model"], dict):
        final_result["research_main_model"] = aggregated["research_main_model_hint"]

    if not final_result.get("title"):
        final_result["title"] = aggregated["title_hint"]

    if not final_result.get("abstract"):
        final_result["abstract"] = aggregated["abstract_hint"]

    if not final_result.get("keywords"):
        final_result["keywords"] = aggregated["keywords_hint"]

    final_result["source_file"] = str(md_path)
    return final_result


def save_all_results(output_path: Path, all_results: List[Dict[str, Any]]) -> None:
    output_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def main():
    start = time.time()
    print("🚀 开始调用 Ollama 处理 md -> 单一汇总 json")

    existing_results = load_existing_output(OUTPUT_JSON_PATH)
    existing_ids = {
        str(item.get("paper_id", "")).strip()
        for item in existing_results
        if isinstance(item, dict)
    }

    all_results = existing_results[:]

    total_ok = 0
    total_fail = 0
    total_skip = 0

    for md_dir in MD_DIRS:
        if not md_dir.exists():
            print(f"⚠️ 文件夹不存在: {md_dir}")
            continue

        md_files = sorted(md_dir.glob("*.md"))
        if not md_files:
            print(f"⚠️ 没找到 md 文件: {md_dir}")
            continue

        print(f"\n📁 处理目录: {md_dir}")
        print(f"📄 md 数量: {len(md_files)}")

        for idx, md_path in enumerate(md_files, start=1):
            print(f"\n[{idx}/{len(md_files)}] 正在处理: {md_path.name}")

            try:
                paper_id = extract_paper_id(md_path.stem)

                if SKIP_EXISTING_IN_OUTPUT and paper_id and paper_id in existing_ids:
                    total_skip += 1
                    print(f"⏭️ 已存在，跳过: paper_id={paper_id}")
                    continue

                result = summarize_one_md(md_path)
                if result is None:
                    total_fail += 1
                    continue

                all_results.append(result)

                if result.get("paper_id"):
                    existing_ids.add(str(result["paper_id"]).strip())

                save_all_results(OUTPUT_JSON_PATH, all_results)

                total_ok += 1
                print(f"✅ 已写入汇总文件: {OUTPUT_JSON_PATH}")

            except Exception as e:
                total_fail += 1
                print(f"❌ 处理失败: {md_path.name}")
                print(f"   错误: {e}")

    elapsed = time.time() - start

    print("\n🎉 全部完成")
    print(f"输出文件: {OUTPUT_JSON_PATH}")
    print(f"成功: {total_ok}")
    print(f"失败: {total_fail}")
    print(f"跳过: {total_skip}")
    print(f"总耗时: {elapsed:.1f} 秒")


if __name__ == "__main__":
    main()