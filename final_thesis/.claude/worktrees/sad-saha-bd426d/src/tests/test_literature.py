import json
from pathlib import Path

from weibo_thesis.literature import filter_candidate_papers
from weibo_thesis.literature import sync_literature


def test_filter_candidate_papers_matches_required_topics():
    rows = [
        {
            "title": "Predicting Social Media Popularity With Large Language Models",
            "corpusId": 273569481,
        },
        {
            "title": "Transformer-based Prediction of Emotional Reactions",
            "corpusId": 260063129,
        },
        {"title": "Unrelated chemistry paper", "corpusId": 1},
    ]

    selected = filter_candidate_papers(rows)

    assert [row["corpusId"] for row in selected] == [273569481, 260063129]


def test_sync_literature_copies_local_pdf_and_uses_chinese_text(tmp_path):
    reference_dir = tmp_path / "参考文献"
    output_dir = reference_dir / "codex"
    reference_dir.mkdir()

    selected_row = {
        "title": "示例微博热门度论文",
        "corpusId": 123,
        "year": 2024,
        "venue": "示例期刊",
        "url": "https://api.semanticscholar.org/CorpusId:123",
        "abstract": "This paper studies social media popularity.",
    }
    (reference_dir / "papers.json").write_text(
        json.dumps({"papers": [selected_row]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (reference_dir / "papers (1).json").write_text(
        json.dumps({"papers": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    (reference_dir / "paper_123.pdf").write_bytes(b"%PDF-1.4 local copy")

    selected, csv_path, md_path = sync_literature(reference_dir, output_dir)

    assert len(selected) == 1
    assert (output_dir / "paper_123.pdf").exists()
    assert "pdf_status" in csv_path.read_text(encoding="utf-8-sig")
    assert "local_copy" in csv_path.read_text(encoding="utf-8-sig")
    markdown = md_path.read_text(encoding="utf-8")
    assert "# 选中文献清单" in markdown
    assert "来源：`papers.json`、`papers (1).json`" in markdown
    assert "PDF状态：local_copy" in markdown


def test_sync_literature_replaces_zero_byte_placeholder_with_local_pdf(tmp_path):
    reference_dir = tmp_path / "参考文献"
    output_dir = reference_dir / "codex"
    reference_dir.mkdir()
    output_dir.mkdir()

    selected_row = {
        "title": "示例微博热门度论文",
        "corpusId": 123,
        "year": 2024,
        "venue": "示例期刊",
        "url": "https://api.semanticscholar.org/CorpusId:123",
        "abstract": "This paper studies social media popularity.",
    }
    (reference_dir / "papers.json").write_text(
        json.dumps({"papers": [selected_row]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (reference_dir / "papers (1).json").write_text(
        json.dumps({"papers": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    source_bytes = b"%PDF-1.4 local copy"
    (reference_dir / "paper_123.pdf").write_bytes(source_bytes)
    (output_dir / "paper_123.pdf").write_bytes(b"")

    selected, csv_path, md_path = sync_literature(reference_dir, output_dir)

    assert len(selected) == 1
    assert (output_dir / "paper_123.pdf").read_bytes() == source_bytes
    assert "local_copy" in csv_path.read_text(encoding="utf-8-sig")
    assert "PDF状态：local_copy" in md_path.read_text(encoding="utf-8")


def test_sync_literature_attempts_download_for_semantic_scholar_url(
    tmp_path, monkeypatch
):
    reference_dir = tmp_path / "参考文献"
    output_dir = reference_dir / "codex"
    reference_dir.mkdir()

    selected_row = {
        "title": "示例微博热门度论文",
        "corpusId": 456,
        "year": 2024,
        "venue": "示例会议",
        "url": "https://api.semanticscholar.org/CorpusId:456",
        "abstract": "This paper studies social media popularity.",
    }
    (reference_dir / "papers.json").write_text(
        json.dumps({"papers": [selected_row]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (reference_dir / "papers (1).json").write_text(
        json.dumps({"papers": []}, ensure_ascii=False),
        encoding="utf-8",
    )

    calls: list[tuple[str, str]] = []

    def fake_urlretrieve(url: str, filename: str):
        calls.append((url, filename))
        Path(filename).write_bytes(b"%PDF-1.4 downloaded")
        return filename, None

    monkeypatch.setattr("weibo_thesis.literature.urlretrieve", fake_urlretrieve)

    selected, csv_path, md_path = sync_literature(reference_dir, output_dir)

    assert len(selected) == 1
    assert calls == [
        (
            "https://api.semanticscholar.org/CorpusId:456",
            str(output_dir / "paper_456.pdf.part"),
        )
    ]
    assert (output_dir / "paper_456.pdf").exists()
    assert "downloaded" in csv_path.read_text(encoding="utf-8-sig")
    assert "PDF状态：downloaded" in md_path.read_text(encoding="utf-8")


def test_sync_literature_removes_failed_download_placeholder(
    tmp_path, monkeypatch
):
    reference_dir = tmp_path / "参考文献"
    output_dir = reference_dir / "codex"
    reference_dir.mkdir()

    selected_row = {
        "title": "示例微博热门度论文",
        "corpusId": 789,
        "year": 2024,
        "venue": "示例会议",
        "url": "https://api.semanticscholar.org/CorpusId:789",
        "abstract": "This paper studies social media popularity.",
    }
    (reference_dir / "papers.json").write_text(
        json.dumps({"papers": [selected_row]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (reference_dir / "papers (1).json").write_text(
        json.dumps({"papers": []}, ensure_ascii=False),
        encoding="utf-8",
    )

    def fake_urlretrieve(url: str, filename: str):
        Path(filename).touch()
        raise RuntimeError("download failed")

    monkeypatch.setattr("weibo_thesis.literature.urlretrieve", fake_urlretrieve)

    selected, csv_path, md_path = sync_literature(reference_dir, output_dir)

    assert len(selected) == 1
    assert not (output_dir / "paper_789.pdf").exists()
    assert "download_failed" in csv_path.read_text(encoding="utf-8-sig")
    assert "PDF状态：download_failed" in md_path.read_text(encoding="utf-8")
