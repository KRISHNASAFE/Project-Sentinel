
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "ai-engine")
)

import pytest
from document_loader import chunk_text, load_documents

def test_chunk_text_returns_chunks():
    text = "Project Sentinel " * 150

    chunks = chunk_text(text, "sample.md", chunk_size=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert chunks[0].source == "sample.md"
    assert chunks[0].chunk_index == 0


def test_chunk_text_preserves_short_text():
    chunks = chunk_text("Hello Sentinel", "sample.md")

    assert len(chunks) == 1
    assert chunks[0].text == "Hello Sentinel"


def test_chunk_text_handles_empty_text():
    assert chunk_text("   ", "sample.md") == []


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Some text", "sample.md", 100, 100)


def test_load_documents_reads_supported_files(tmp_path):
    (tmp_path / "first.md").write_text(
        "Project Sentinel knowledge", encoding="utf-8"
    )
    (tmp_path / "ignored.pdf").write_text(
        "Ignore this", encoding="utf-8"
    )

    chunks = load_documents(tmp_path)

    assert len(chunks) == 1
    assert chunks[0].source == "first.md"


def test_load_documents_rejects_oversized_file(tmp_path):
    (tmp_path / "large.txt").write_text(
        "A" * 1_000_001, encoding="utf-8"
    )

    with pytest.raises(ValueError, match="exceeds 1 MB"):
        load_documents(tmp_path)


def test_load_documents_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")
