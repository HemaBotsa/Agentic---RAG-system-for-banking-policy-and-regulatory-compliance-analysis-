"""Basic RAG Baseline for Banking Policy Q&A.

Retrieves top-k evidence chunks from ChromaDB, formats numbered citations,
and asks the LLM to answer strictly from the retrieved regulatory evidence.
"""

import argparse

from backend.src.config import TOP_K_RESULTS
from backend.src.llm import generate_text
from backend.src.vectorstore import search_policies

INSUFFICIENT_EVIDENCE_MSG = (
    "Insufficient evidence in the uploaded banking policy documents."
)


def format_evidence_blocks(chunks: list[dict]) -> str:
    """Format retrieved chunks into numbered evidence blocks with source and page."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] [Source: {chunk['source']}, Page: {chunk['page']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def build_rag_prompt(question: str, evidence_text: str) -> str:
    """Construct a strict citation-grounded prompt for regulatory Q&A."""
    return (
        "You are a banking regulatory compliance assistant.\n"
        "Follow these strict rules:\n"
        "1. Answer ONLY using the provided evidence blocks below.\n"
        "2. Cite every factual claim inline as [filename, Page X].\n"
        f'3. If the evidence does not contain the answer, respond ONLY with:\n'
        f'   "{INSUFFICIENT_EVIDENCE_MSG}"\n\n'
        f"Evidence Blocks:\n{evidence_text}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def answer_question(
    question: str,
    top_k: int = TOP_K_RESULTS,
    source_filter: str | None = None,
) -> dict:
    """Answer a banking policy question using Basic RAG (retrieve -> prompt -> cite).

    Returns:
        Dictionary with keys: `answer`, `sources`, and `mode` (`"basic_rag"`).
    """
    chunks = search_policies(
        query=question,
        top_k=top_k,
        source_filter=source_filter,
    )

    sources = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "snippet": chunk["text"][:250],
            "score": chunk["similarity_score"],
        }
        for chunk in chunks
    ]

    if not chunks:
        return {
            "answer": INSUFFICIENT_EVIDENCE_MSG,
            "sources": [],
            "mode": "basic_rag",
        }

    evidence_text = format_evidence_blocks(chunks)
    prompt = build_rag_prompt(question=question, evidence_text=evidence_text)

    try:
        answer = generate_text(prompt=prompt, temperature=0.1)
    except Exception as exc:
        answer = f"Error generating response: {exc}"

    return {
        "answer": answer,
        "sources": sources,
        "mode": "basic_rag",
    }


def main() -> None:
    """CLI test running 1 in-scope KYC question and 1 out-of-scope question."""
    parser = argparse.ArgumentParser(
        description="Test Basic RAG baseline on banking policy questions."
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Optional single question to run instead of the 2 default CLI test queries.",
    )
    args = parser.parse_args()

    test_questions = (
        [args.question]
        if args.question
        else [
            "What is the RBI periodic KYC updation frequency for high-risk, medium-risk, and low-risk customers?",
            "What is the capital of Mars?",
        ]
    )

    for idx, question in enumerate(test_questions, start=1):
        print(f"\n=== Test {idx}: {question} ===")
        result = answer_question(question)
        print(f"Mode: {result['mode']}")
        print(f"Answer:\n{result['answer']}")
        print("Retrieved Sources:")
        for src in result["sources"]:
            print(
                f"  - [{src['source']}, Page {src['page']}] "
                f"(score={src['score']:.4f})"
            )


if __name__ == "__main__":
    main()
