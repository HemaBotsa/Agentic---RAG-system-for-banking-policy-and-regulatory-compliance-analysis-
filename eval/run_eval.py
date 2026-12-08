"""Benchmark evaluation script comparing Basic RAG vs. Agentic RAG (CRAG).

Runs a curated banking compliance benchmark across the indexed RBI policies,
records real quality, citation, latency, and retry metrics, and saves results to
`eval/eval_results.csv` for Tab 4 (Evaluation Dashboard).
"""

import argparse
from pathlib import Path

import pandas as pd

from backend.src.comparison_metrics import run_and_measure_comparison
from backend.src.config import EVAL_DIR

BENCHMARK_QUESTIONS: list[dict[str, str]] = [
    {
        "category": "KYC Periodic Updation",
        "query": "What is the RBI periodic KYC updation frequency for high-risk, medium-risk, and low-risk customers?",
    },
    {
        "category": "Video KYC (V-CIP)",
        "query": "What is Video KYC V-CIP and what are its live verification and data storage rules?",
    },
    {
        "category": "Digital Lending (Vague Query)",
        "query": "What are the rules for online loan apps?",
    },
    {
        "category": "IT Audit Trails",
        "query": "What are RBI audit trail and logging requirements for critical IT applications?",
    },
    {
        "category": "Out-of-Scope Guardrail",
        "query": "What is the capital of Mars?",
    },
]


def run_benchmark_evaluation(
    questions: list[dict[str, str]] | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Evaluate Basic RAG vs. Agentic RAG across benchmark questions and save CSV."""
    eval_items = questions or BENCHMARK_QUESTIONS
    csv_path = output_csv or (EVAL_DIR / "eval_results.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for item in eval_items:
        category = item["category"]
        query = item["query"]
        bundle = run_and_measure_comparison(query)
        metrics = bundle["metrics"]
        agentic_status = bundle["agentic"].get("evidence_status", "unknown")

        for mode_key, mode_label, status in (
            ("basic", "Basic RAG", "baseline"),
            ("agentic", "Agentic RAG (CRAG)", agentic_status),
        ):
            m = metrics[mode_key]
            rows.append(
                {
                    "mode": mode_label,
                    "category": category,
                    "query": query,
                    "retrieval_relevance": m["retrieval_relevance"],
                    "citation_coverage": m["citation_coverage"],
                    "grounding_score": m["grounding_score"],
                    "completeness_score": m["completeness_score"],
                    "hallucination_safety": m["hallucination_safety"],
                    "overall_quality": m["overall_quality"],
                    "latency_sec": m["latency_sec"],
                    "retry_count": m["retry_count"],
                    "evidence_status": status,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    """CLI entry point to run the benchmark and print aggregate comparison results."""
    parser = argparse.ArgumentParser(
        description="Run Basic RAG vs. Agentic RAG benchmark and save eval/eval_results.csv."
    )
    parser.add_argument(
        "--output",
        default=str(EVAL_DIR / "eval_results.csv"),
        help="Output CSV path (default: eval/eval_results.csv).",
    )
    args = parser.parse_args()

    df = run_benchmark_evaluation(output_csv=Path(args.output))
    print(f"Saved {len(df)} evaluation rows to: {args.output}\n")

    summary_cols = [
        "retrieval_relevance",
        "citation_coverage",
        "grounding_score",
        "completeness_score",
        "hallucination_safety",
        "overall_quality",
        "latency_sec",
        "retry_count",
    ]
    print("=== Mean Benchmark Comparison ===")
    print(df.groupby("mode", sort=False)[summary_cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
