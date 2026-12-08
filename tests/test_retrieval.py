"""Unit tests for Module 2: Chunking, Embeddings, and Vector Storage (`backend/src/vectorstore.py`)."""

from pathlib import Path
import pymupdf

from backend.src.vectorstore import (
    chunk_pages,
    get_chroma_collection,
    index_policy_folder,
    index_single_pdf,
    search_policies,
)


def _create_test_pdf(pdf_path: Path, page_texts: list[str]) -> Path:
    """Create a temporary PDF file using PyMuPDF for retrieval tests."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_chunk_pages_deterministic_ids_and_metadata() -> None:
    """Verify chunk_pages uses deterministic '{source}_p{page}_c{index}' IDs and keeps metadata."""
    long_text = "RBI KYC periodic updation rules require verification. " * 30
    pages = [{"source": "kyc.pdf", "page": 2, "text": long_text}]

    chunks = chunk_pages(pages, chunk_size=700, chunk_overlap=120)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk["source"] == "kyc.pdf"
        assert chunk["page"] == 2
        assert chunk["chunk_id"] == f"kyc.pdf_p2_c{idx}"
        assert len(chunk["text"]) <= 700


def test_index_upsert_and_search_policies(tmp_path: Path) -> None:
    """Verify folder/single indexing, idempotent upserts, search results, and source filtering."""
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    db_dir = tmp_path / "chroma"

    _create_test_pdf(
        policies_dir / "kyc_test.pdf",
        ["Video-based Customer Identification Process (V-CIP) allows remote KYC verification."],
    )
    extra_pdf = _create_test_pdf(
        tmp_path / "lending_test.pdf",
        ["Digital lenders must disclose Annual Percentage Rate (APR) in the Key Fact Statement."],
    )

    first_count = index_policy_folder(policies_dir, persist_dir=db_dir, collection_name="test_col")
    assert first_count >= 1

    # Re-indexing the same folder should upsert without creating duplicates
    index_policy_folder(policies_dir, persist_dir=db_dir, collection_name="test_col")
    collection = get_chroma_collection(persist_dir=db_dir, collection_name="test_col")
    assert collection.count() == first_count

    # Index an additional single PDF
    added = index_single_pdf(extra_pdf, persist_dir=db_dir, collection_name="test_col")
    assert added >= 1
    assert collection.count() == first_count + added

    # Search across all policies
    results = search_policies(
        "What is Video KYC V-CIP?",
        top_k=2,
        persist_dir=db_dir,
        collection_name="test_col",
    )
    assert len(results) >= 1
    top = results[0]
    assert set(top.keys()) == {"text", "source", "page", "similarity_score"}
    assert top["source"] == "kyc_test.pdf"
    assert top["page"] == 1
    assert -1.0 <= top["similarity_score"] <= 1.0

    # Search with source_filter restricts results to that PDF
    filtered = search_policies(
        "What is APR disclosure?",
        top_k=5,
        source_filter="lending_test.pdf",
        persist_dir=db_dir,
        collection_name="test_col",
    )
    assert len(filtered) == 1
    assert filtered[0]["source"] == "lending_test.pdf"
