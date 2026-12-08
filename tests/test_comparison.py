"""Unit tests for `backend/src/comparison_metrics.py` and `backend/src/comparison_charts.py`."""

import pandas as pd
import plotly.graph_objects as go
import pytest

import backend.src.comparison_metrics as cm_module
from backend.src.comparison_charts import (
    AGENTIC_COLOR,
    BASIC_COLOR,
    build_benchmark_bar_chart,
    build_capability_radar_chart,
    build_category_comparison_chart,
    build_quality_latency_chart,
    build_scorecard_bar_chart,
    export_comparison_chart_png,
)
from eval.run_eval import run_benchmark_evaluation


def test_compute_comparison_metrics_with_llm_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify retrieval, citation coverage, LLM scores, latency, and deltas."""
    basic_result = {
        "answer": "High-risk KYC must be updated every 2 years [rbi_kyc_master_direction.pdf, Page 39].",
        "sources": [
            {"source": "rbi_kyc_master_direction.pdf", "page": 39, "snippet": "...", "score": 0.65}
        ],
        "mode": "basic_rag",
    }
    agentic_result = {
        "final_answer": (
            "High-risk customer KYC must be updated at least once every two years [rbi_kyc_master_direction.pdf, Page 39].\n"
            "Medium-risk customers require updation once every eight years [rbi_kyc_master_direction.pdf, Page 40]."
        ),
        "relevant_chunks": [
            {"source": "rbi_kyc_master_direction.pdf", "page": 39, "text": "...", "similarity_score": 0.72},
            {"source": "rbi_kyc_master_direction.pdf", "page": 40, "text": "...", "similarity_score": 0.68},
        ],
        "citations": [
            {"source": "rbi_kyc_master_direction.pdf", "page": 39, "snippet": "...", "score": 0.72},
            {"source": "rbi_kyc_master_direction.pdf", "page": 40, "snippet": "...", "score": 0.68},
        ],
        "evidence_status": "strong",
        "retry_count": 1,
    }

    monkeypatch.setattr(
        cm_module,
        "generate_text",
        lambda prompt, temperature=0.0: (
            '{"basic": {"grounding_score": 82, "completeness_score": 60, "hallucination_safety": 85}, '
            '"agentic": {"grounding_score": 96, "completeness_score": 94, "hallucination_safety": 98}}'
        ),
    )

    metrics = cm_module.compute_comparison_metrics(
        query="What is periodic KYC updation frequency?",
        basic_result=basic_result,
        agentic_result=agentic_result,
        basic_latency_sec=1.25,
        agentic_latency_sec=2.84,
    )

    assert metrics["basic"]["retrieval_relevance"] == 65.0
    assert metrics["agentic"]["retrieval_relevance"] == 70.0
    assert metrics["basic"]["citation_coverage"] == 100.0
    assert metrics["agentic"]["citation_coverage"] == 100.0
    assert metrics["basic"]["grounding_score"] == 82.0
    assert metrics["agentic"]["grounding_score"] == 96.0
    assert metrics["basic"]["retry_count"] == 0
    assert metrics["agentic"]["retry_count"] == 1
    assert metrics["basic"]["latency_sec"] == 1.25
    assert metrics["agentic"]["latency_sec"] == 2.84
    assert metrics["deltas"]["grounding_score"] == 14.0
    assert metrics["deltas"]["overall_quality"] > 0


def test_compute_comparison_metrics_malformed_json_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify malformed LLM JSON triggers safe deterministic fallback without crashing."""
    monkeypatch.setattr(cm_module, "generate_text", lambda prompt, temperature=0.0: "NOT VALID JSON {{{")

    metrics = cm_module.compute_comparison_metrics(
        query="What is the capital of Mars?",
        basic_result={"answer": "Insufficient evidence in the uploaded banking policy documents.", "sources": []},
        agentic_result={"final_answer": "Insufficient Evidence: no matching rules.", "relevant_chunks": [], "evidence_status": "insufficient", "retry_count": 2},
        basic_latency_sec=0.8,
        agentic_latency_sec=3.1,
    )

    assert metrics["basic"]["hallucination_safety"] == 95.0
    assert metrics["agentic"]["hallucination_safety"] == 95.0
    assert metrics["agentic"]["retry_count"] == 2


def test_plotly_charts_and_png_export() -> None:
    """Verify all 3 Plotly charts, benchmark bar chart, and 300-DPI PNG export."""
    basic = {
        "retrieval_relevance": 62.0,
        "citation_coverage": 70.0,
        "grounding_score": 76.0,
        "completeness_score": 65.0,
        "hallucination_safety": 80.0,
        "overall_quality": 70.6,
        "latency_sec": 1.15,
        "retry_count": 0,
    }
    agentic = {
        "retrieval_relevance": 74.0,
        "citation_coverage": 100.0,
        "grounding_score": 94.0,
        "completeness_score": 90.0,
        "hallucination_safety": 96.0,
        "overall_quality": 90.8,
        "latency_sec": 2.95,
        "retry_count": 1,
    }

    bar_fig = build_scorecard_bar_chart(basic, agentic)
    radar_fig = build_capability_radar_chart(basic, agentic)
    tradeoff_fig = build_quality_latency_chart(basic, agentic)

    assert isinstance(bar_fig, go.Figure)
    assert isinstance(radar_fig, go.Figure)
    assert isinstance(tradeoff_fig, go.Figure)
    assert bar_fig.data[0].marker.color == BASIC_COLOR
    assert bar_fig.data[1].marker.color == AGENTIC_COLOR

    df_eval = pd.DataFrame(
        [
            {"mode": "Basic RAG", "faithfulness": 0.72, "answer_relevancy": 0.68},
            {"mode": "Agentic RAG", "faithfulness": 0.91, "answer_relevancy": 0.89},
        ]
    )
    bench_fig = build_benchmark_bar_chart(df_eval)
    assert isinstance(bench_fig, go.Figure)
    assert len(bench_fig.data) == 2

    png_bytes = export_comparison_chart_png(basic, agentic, "What is Video KYC V-CIP?")
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 10_000


def test_benchmark_runner_and_category_chart(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify benchmark runner saves eval CSV and category comparison chart builds."""
    import eval.run_eval as eval_mod

    def fake_compare(query: str, source_filter=None) -> dict:
        return {
            "agentic": {"evidence_status": "strong"},
            "basic": {},
            "metrics": {
                "query": query,
                "basic": {
                    "retrieval_relevance": 60.0,
                    "citation_coverage": 70.0,
                    "grounding_score": 75.0,
                    "completeness_score": 65.0,
                    "hallucination_safety": 80.0,
                    "overall_quality": 70.0,
                    "latency_sec": 1.2,
                    "retry_count": 0,
                },
                "agentic": {
                    "retrieval_relevance": 74.0,
                    "citation_coverage": 95.0,
                    "grounding_score": 92.0,
                    "completeness_score": 90.0,
                    "hallucination_safety": 96.0,
                    "overall_quality": 89.4,
                    "latency_sec": 2.5,
                    "retry_count": 1,
                },
            },
        }

    monkeypatch.setattr(eval_mod, "run_and_measure_comparison", fake_compare)
    out_csv = tmp_path / "eval_results.csv"
    df = run_benchmark_evaluation(
        questions=[{"category": "KYC", "query": "What is V-CIP?"}],
        output_csv=out_csv,
    )

    assert out_csv.is_file()
    assert len(df) == 2
    assert set(df["mode"]) == {"Basic RAG", "Agentic RAG (CRAG)"}

    cat_fig = build_category_comparison_chart(df)
    assert isinstance(cat_fig, go.Figure)
    assert len(cat_fig.data) == 2
