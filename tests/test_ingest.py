"""Unit tests for Module 1: Document Ingestion (`backend/src/ingest.py`)."""

from pathlib import Path
import pymupdf
import pytest

from backend.src.ingest import clean_text, extract_pdf_pages, load_pdfs


def _create_sample_pdf(pdf_path: Path, page_texts: list[str]) -> Path:
    """Create a temporary multi-page PDF for testing using PyMuPDF."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    """Verify broken hyphenated words and extra spaces are cleaned."""
    raw = "RBI   regu-\nlation    requires   strict\n\n\n\ncompliance."
    cleaned = clean_text(raw)
    assert "regulation" in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_pdf_pages_metadata_and_skip_empty(tmp_path: Path) -> None:
    """Verify metadata keys ('source', 'page', 'text'), 1-based indexing, and empty-page skipping."""
    pdf_file = _create_sample_pdf(
        tmp_path / "sample_policy.pdf",
        [
            "Page one policy   text with hy-\nphenation.",
            "",  # Completely empty page should be skipped
            "Page three content.",
        ],
    )

    pages = extract_pdf_pages(pdf_file)

    assert len(pages) == 2
    for item in pages:
        assert set(item.keys()) == {"source", "page", "text"}
        assert item["source"] == "sample_policy.pdf"
        assert isinstance(item["page"], int)
        assert item["text"]

    # Page numbers must start at 1 and preserve real PDF page numbers
    assert pages[0]["page"] == 1
    assert "hyphenation" in pages[0]["text"]
    assert pages[1]["page"] == 3


def test_load_pdfs_supports_folder_and_single_file(tmp_path: Path) -> None:
    """Verify load_pdfs works for both a folder of PDFs and a single PDF path."""
    pdf_a = _create_sample_pdf(tmp_path / "a_policy.pdf", ["Alpha content."])
    _create_sample_pdf(tmp_path / "b_policy.pdf", ["Beta content."])

    single_result = load_pdfs(pdf_a)
    assert len(single_result) == 1
    assert single_result[0]["source"] == "a_policy.pdf"
    assert single_result[0]["page"] == 1

    folder_result = load_pdfs(tmp_path)
    assert len(folder_result) == 2
    assert [p["source"] for p in folder_result] == ["a_policy.pdf", "b_policy.pdf"]
    assert all(p["page"] == 1 for p in folder_result)


def test_load_pdfs_missing_path_raises(tmp_path: Path) -> None:
    """Verify missing paths raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_pdfs(tmp_path / "does_not_exist.pdf")
