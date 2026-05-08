from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

TOPIC_TERMS = [
    "popularity",
    "social media",
    "weibo",
    "微博",
    "transformer",
    "sentiment",
    "lightgbm",
    "shap",
    "explainable",
]

SOURCE_FILENAMES = ("papers.json", "papers (1).json")
CSV_FIELDNAMES = ("title", "corpusId", "year", "url", "pdf_status", "pdf_file")


def load_json_records(path: Path | str) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]

    if isinstance(data, dict):
        papers = data.get("papers")
        if isinstance(papers, list):
            return [row for row in papers if isinstance(row, dict)]

        rows: list[dict[str, Any]] = []
        for value in data.values():
            if isinstance(value, list):
                rows.extend(row for row in value if isinstance(row, dict))
            elif isinstance(value, dict):
                rows.append(value)
        return rows

    return []


def filter_candidate_papers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        blob = " ".join(str(row.get(key, "")) for key in ("title", "abstract", "venue")).casefold()
        if any(term.casefold() in blob for term in TOPIC_TERMS):
            selected.append(row)
    return selected


def collect_selected_literature(reference_dir: Path) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for filename in SOURCE_FILENAMES:
        source_path = reference_dir / filename
        for row in filter_candidate_papers(load_json_records(source_path)):
            key = str(row.get("corpusId") or row.get("CorpusId") or row.get("url") or row.get("title") or "")
            if key in seen:
                continue
            seen.add(key)
            selected.append(row)

    return selected


def _normalize_corpus_id(row: dict[str, Any]) -> Any:
    return row.get("corpusId") or row.get("CorpusId") or ""


def _text_value(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _corpus_id_value(row: dict[str, Any]) -> str:
    corpus_id = row.get("corpusId") or row.get("CorpusId")
    return "" if corpus_id in (None, "") else str(corpus_id)


def _pdf_filename(row: dict[str, Any]) -> str:
    corpus_id = _corpus_id_value(row)
    return f"paper_{corpus_id}.pdf" if corpus_id else ""


def _is_truthy_pdf(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def _remove_if_empty(path: Path) -> None:
    if path.exists() and path.is_file() and path.stat().st_size == 0:
        path.unlink()


def _candidate_pdf_url(row: dict[str, Any]) -> str:
    url = _text_value(row.get("url"))
    if not url:
        return ""

    url_without_query = url.split("?", 1)[0].lower()
    if url_without_query.endswith(".pdf"):
        return url

    if "api.semanticscholar.org/corpusid:" in url.lower():
        return url

    return ""


def _clean_placeholder_pdfs(output_dir: Path) -> None:
    for pdf_path in output_dir.glob("paper_*.pdf"):
        _remove_if_empty(pdf_path)


def _download_pdf(pdf_url: str, output_pdf: Path) -> bool:
    temp_pdf = output_pdf.with_name(f"{output_pdf.name}.part")
    if temp_pdf.exists():
        temp_pdf.unlink()

    try:
        urlretrieve(pdf_url, str(temp_pdf))
        if not _is_truthy_pdf(temp_pdf):
            raise ValueError("downloaded PDF was empty")
        temp_pdf.replace(output_pdf)
        return True
    except Exception:
        if temp_pdf.exists():
            temp_pdf.unlink()
        return False


def sync_pdf_artifact(row: dict[str, Any], reference_dir: Path, output_dir: Path) -> tuple[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_name = _pdf_filename(row)
    if not pdf_name:
        return "missing", ""

    source_pdf = reference_dir / pdf_name
    output_pdf = output_dir / pdf_name

    if _is_truthy_pdf(source_pdf):
        shutil.copy2(source_pdf, output_pdf)
        return "local_copy", pdf_name

    if _is_truthy_pdf(output_pdf):
        return "existing", pdf_name

    _remove_if_empty(output_pdf)

    pdf_url = _candidate_pdf_url(row)
    if not pdf_url:
        _remove_if_empty(output_pdf)
        return "missing", ""

    if not _download_pdf(pdf_url, output_pdf):
        _remove_if_empty(output_pdf)
        return "download_failed", pdf_name

    return "downloaded", pdf_name


def sync_pdf_artifacts(selected: list[dict[str, Any]], reference_dir: Path, output_dir: Path) -> None:
    _clean_placeholder_pdfs(output_dir)
    for row in selected:
        pdf_status, pdf_file = sync_pdf_artifact(row, reference_dir, output_dir)
        row["pdf_status"] = pdf_status
        row["pdf_file"] = pdf_file


def write_selected_literature(selected: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "selected_literature.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "title": row.get("title", ""),
                    "corpusId": _normalize_corpus_id(row),
                    "year": row.get("year", ""),
                    "url": row.get("url", ""),
                    "pdf_status": row.get("pdf_status", ""),
                    "pdf_file": row.get("pdf_file", ""),
                }
            )

    md_path = output_dir / "selected_literature.md"
    md_lines = [
        "# 选中文献清单",
        "",
        "来源：`papers.json`、`papers (1).json`",
        "",
    ]
    for index, row in enumerate(selected, start=1):
        title = _text_value(row.get("title")) or "Untitled"
        year = row.get("year", "")
        venue = _text_value(row.get("venue"))
        corpus_id = _normalize_corpus_id(row)
        url = _text_value(row.get("url"))
        pdf_status = _text_value(row.get("pdf_status")) or "missing"
        pdf_file = _text_value(row.get("pdf_file")) or "无"
        md_lines.append(f"{index}. {title}")
        details: list[str] = []
        if year:
            details.append(str(year))
        if venue:
            details.append(venue)
        if details:
            md_lines.append(f"   - {'; '.join(details)}")
        md_lines.append(f"   - CorpusId: {corpus_id}")
        md_lines.append(f"   - URL: {url}")
        md_lines.append(f"   - PDF状态：{pdf_status}")
        md_lines.append(f"   - PDF文件：{pdf_file}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    return csv_path, md_path


def sync_literature(reference_dir: Path, output_dir: Path) -> tuple[list[dict[str, Any]], Path, Path]:
    selected = collect_selected_literature(reference_dir)
    sync_pdf_artifacts(selected, reference_dir, output_dir)
    csv_path, md_path = write_selected_literature(selected, output_dir)
    return selected, csv_path, md_path
