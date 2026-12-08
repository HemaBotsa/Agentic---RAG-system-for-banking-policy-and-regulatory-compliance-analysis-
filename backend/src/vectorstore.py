"""Module 2: Text Chunking, Embeddings, and ChromaDB Vector Storage.

Splits extracted RBI policy pages into overlapping chunks, embeds them locally
using SentenceTransformers (`all-MiniLM-L6-v2`), and persists them in a local
ChromaDB collection with cosine similarity and deterministic upsert IDs.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    RBI_POLICIES_DIR,
    TOP_K_RESULTS,
)
from backend.src.ingest import load_pdfs


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL):
    """Load and cache the SentenceTransformer embedding model (lazy + offline-first)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def get_chroma_collection(
    persist_dir: str | Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
):
    """Open (or create) a persistent ChromaDB collection using cosine distance."""
    db_path = Path(persist_dir)
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_pages(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split extracted PDF pages into overlapping chunks with deterministic IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[dict] = []
    for page_item in pages:
        source = page_item["source"]
        page_num = page_item["page"]
        splits = splitter.split_text(page_item["text"])

        for idx, chunk_text in enumerate(splits):
            chunk_id = f"{source}_p{page_num}_c{idx}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "source": source,
                    "page": page_num,
                }
            )

    return chunks


def _upsert_chunks(
    chunks: list[dict],
    persist_dir: str | Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    batch_size: int = 200,
) -> int:
    """Embed and upsert chunks into ChromaDB in batches."""
    if not chunks:
        return 0

    model = get_embedding_model()
    collection = get_chroma_collection(persist_dir, collection_name)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [item["text"] for item in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids=[item["chunk_id"] for item in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": item["source"],
                    "page": item["page"],
                    "chunk_id": item["chunk_id"],
                }
                for item in batch
            ],
        )

    return len(chunks)


def index_policy_folder(
    folder_path: str | Path = RBI_POLICIES_DIR,
    persist_dir: str | Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> int:
    """Load all PDFs in a folder, chunk them, and upsert into ChromaDB."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"Policy folder not found: {folder}")

    pages = load_pdfs(folder)
    chunks = chunk_pages(pages)
    return _upsert_chunks(chunks, persist_dir=persist_dir, collection_name=collection_name)


def index_single_pdf(
    pdf_path: str | Path,
    persist_dir: str | Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> int:
    """Load a single PDF file, chunk it, and upsert into ChromaDB."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages = load_pdfs(path)
    chunks = chunk_pages(pages)
    return _upsert_chunks(chunks, persist_dir=persist_dir, collection_name=collection_name)


def search_policies(
    query: str,
    top_k: int = TOP_K_RESULTS,
    source_filter: str | None = None,
    persist_dir: str | Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> list[dict]:
    """Search ChromaDB for regulatory chunks most similar to `query`.

    Returns:
        List of dicts with keys: `text`, `source`, `page`, and `similarity_score`.
    """
    if not query or not query.strip():
        return []

    collection = get_chroma_collection(persist_dir, collection_name)
    where_clause = {"source": source_filter} if source_filter else None

    if where_clause:
        matching_count = len(collection.get(where=where_clause, include=[])["ids"])
    else:
        matching_count = collection.count()

    if matching_count == 0:
        return []

    model = get_embedding_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, matching_count),
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    formatted: list[dict] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        formatted.append(
            {
                "text": doc,
                "source": meta["source"],
                "page": meta["page"],
                "similarity_score": round(1.0 - float(dist), 4),
            }
        )

    return formatted


def get_indexed_documents(
    persist_dir: str | Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> dict[str, int]:
    """Return a sorted mapping of indexed PDF filenames to their chunk counts."""
    collection = get_chroma_collection(persist_dir, collection_name)
    if collection.count() == 0:
        return {}

    records = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in records.get("metadatas") or []:
        if meta and "source" in meta:
            src = str(meta["source"])
            counts[src] = counts.get(src, 0) + 1
    return dict(sorted(counts.items()))


def main() -> None:
    """CLI entry point to index RBI PDFs and run sample retrieval queries."""
    parser = argparse.ArgumentParser(
        description="Index RBI policy PDFs into ChromaDB and test semantic retrieval."
    )
    parser.add_argument(
        "--folder",
        default=str(RBI_POLICIES_DIR),
        help="Folder containing RBI PDFs (default: data/policies/).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip indexing and only run sample search queries.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of results to show per sample query (default: 3).",
    )
    args = parser.parse_args()

    if not args.skip_index:
        print(f"Indexing PDFs from: {args.folder}")
        indexed_count = index_policy_folder(args.folder)
        collection = get_chroma_collection()
        print(
            f"Upserted {indexed_count} chunks. "
            f"Total chunks in ChromaDB collection '{CHROMA_COLLECTION_NAME}': {collection.count()}"
        )

    sample_queries = [
        "What is Video KYC V-CIP?",
        "What are APR disclosure rules for digital lending?",
        "What are RBI audit trail requirements?",
    ]

    for query in sample_queries:
        print(f"\n=== Query: {query} ===")
        hits = search_policies(query, top_k=args.top_k)
        for rank, hit in enumerate(hits, start=1):
            snippet = hit["text"][:180].replace("\n", " ")
            print(
                f"  {rank}. [{hit['source']} | Page {hit['page']} | "
                f"Score: {hit['similarity_score']:.4f}] {snippet}..."
            )


if __name__ == "__main__":
    main()
