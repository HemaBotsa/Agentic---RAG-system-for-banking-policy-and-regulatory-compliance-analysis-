"""Module 1: Document Ingestion using PyMuPDF.

Reads official RBI PDFs from a folder (default: `data/policies/`) or a single
uploaded PDF file, extracts cleaned text page by page, skips blank pages, and
returns a list of page dictionaries ready for chunking in Module 2.
"""

import argparse
import re
from pathlib import Path

import pymupdf

from backend.src.config import RBI_POLICIES_DIR


def clean_text(raw_text: str) -> str:
    """Clean broken hyphenated line breaks and excess whitespace from PDF text."""
    if not raw_text:
        return ""

    # Normalize Windows/old Mac line endings to Unix newlines.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin words broken across a line break by a hyphen (e.g., "regu-\nlation").
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])", "", text)

    # Collapse repeated spaces/tabs within each line and strip line edges.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse 3 or more consecutive newlines down to a single blank line.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pdf_pages(pdf_path: str | Path) -> list[dict]:
    """Extract non-empty, cleaned pages with metadata from a single PDF file.

    Args:
        pdf_path: Path to a single `.pdf` file.

    Returns:
        A list of dicts, each containing:
            - "source": PDF filename (e.g., "rbi_kyc_master_direction.pdf")
            - "page": 1-indexed page number (int)
            - "text": cleaned text content of the page
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    pages: list[dict] = []
    with pymupdf.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            cleaned_text = clean_text(page.get_text("text"))
            if not cleaned_text:
                continue

            pages.append(
                {
                    "source": path.name,
                    "page": page_number,
                    "text": cleaned_text,
                }
            )

    return pages


def load_pdfs(input_path: str | Path | None = None) -> list[dict]:
    """Load and extract pages from a PDF folder or a single PDF file.

    Args:
        input_path: Folder containing `.pdf` files or path to a single PDF.
            Defaults to `RBI_POLICIES_DIR` (`data/policies/`).

    Returns:
        Combined list of page metadata dictionaries across all loaded PDFs.
    """
    target = Path(input_path) if input_path is not None else RBI_POLICIES_DIR

    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    if target.is_file():
        return extract_pdf_pages(target)

    pdf_files = sorted(
        p for p in target.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )

    all_pages: list[dict] = []
    for pdf_file in pdf_files:
        all_pages.extend(extract_pdf_pages(pdf_file))

    return all_pages


def main() -> None:
    """CLI entry point to inspect ingested PDFs and print page 1 previews."""
    parser = argparse.ArgumentParser(
        description="Ingest RBI policy PDFs and preview extracted text."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Optional path to a PDF file or directory (default: data/policies/).",
    )
    args = parser.parse_args()

    pages = load_pdfs(args.path)

    # Group pages by source filename while preserving file order.
    pages_by_source: dict[str, list[dict]] = {}
    for item in pages:
        pages_by_source.setdefault(item["source"], []).append(item)

    print(f"Loaded {len(pages_by_source)} PDF(s) and {len(pages)} non-empty page(s).")
    for source, file_pages in pages_by_source.items():
        page_one = next((p for p in file_pages if p["page"] == 1), file_pages[0])
        preview = page_one["text"][:200].replace("\n", " ")
        print(f"\n[{source}] ({len(file_pages)} non-empty pages)")
        print(f"  Page {page_one['page']} preview: {preview}")


if __name__ == "__main__":
    main()
