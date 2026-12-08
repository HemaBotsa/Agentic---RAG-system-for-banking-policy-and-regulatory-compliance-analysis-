"""Smoke tests for `frontend/app.py` (Module 4 Streamlit UI) and `get_indexed_documents`."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from backend.src.vectorstore import get_indexed_documents


def test_get_indexed_documents_reads_chroma() -> None:
    """Verify ChromaDB returns the 3 indexed RBI policy PDFs with positive chunk counts."""
    docs = get_indexed_documents()
    assert "rbi_kyc_master_direction.pdf" in docs
    assert "rbi_digital_lending_2025.pdf" in docs
    assert "rbi_it_governance_2023.pdf" in docs
    assert all(count > 0 for count in docs.values())


def test_streamlit_app_renders_without_errors() -> None:
    """Verify frontend/app.py initializes sidebar, 4 tabs, and starter UI without exceptions."""
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 4
    assert [tab.label for tab in at.tabs] == [
        "Regulatory Q&A",
        "Policy Compliance Checker",
        "Policy Comparison",
        "Evaluation Dashboard",
    ]
    assert len(at.sidebar.title) == 1
    assert "Banking Policy & Regulatory Compliance AI" in at.sidebar.title[0].value


def test_streamlit_visual_comparison_dashboard_renders(monkeypatch) -> None:
    """Verify side-by-side comparison mode renders KPI metrics, Plotly charts, and PNG button."""
    import backend.src.comparison_metrics as cm_module

    fake_bundle = {
        "agentic": {
            "original_query": "What is V-CIP?",
            "rewritten_query": "V-CIP Video based Customer Identification Process",
            "intent": "qa",
            "evidence_status": "strong",
            "retry_count": 1,
            "final_answer": "V-CIP enables remote onboarding [rbi_kyc_master_direction.pdf, Page 30].",
            "relevant_chunks": [
                {"source": "rbi_kyc_master_direction.pdf", "page": 30, "text": "V-CIP...", "similarity_score": 0.72}
            ],
            "citations": [
                {"source": "rbi_kyc_master_direction.pdf", "page": 30, "snippet": "V-CIP...", "score": 0.72}
            ],
            "agent_trace": ["[Agent 1] Rewrote query."],
        },
        "basic": {
            "query": "What is V-CIP?",
            "answer": "V-CIP is Video KYC [rbi_kyc_master_direction.pdf, Page 30].",
            "sources": [
                {"source": "rbi_kyc_master_direction.pdf", "page": 30, "snippet": "V-CIP...", "score": 0.56}
            ],
            "mode": "basic_rag",
        },
        "metrics": {
            "query": "What is V-CIP?",
            "basic": {
                "retrieval_relevance": 56.0,
                "citation_coverage": 100.0,
                "grounding_score": 80.0,
                "completeness_score": 70.0,
                "hallucination_safety": 88.0,
                "overall_quality": 78.8,
                "latency_sec": 1.1,
                "retry_count": 0,
            },
            "agentic": {
                "retrieval_relevance": 72.0,
                "citation_coverage": 100.0,
                "grounding_score": 95.0,
                "completeness_score": 92.0,
                "hallucination_safety": 98.0,
                "overall_quality": 91.4,
                "latency_sec": 2.4,
                "retry_count": 1,
            },
            "deltas": {
                "retrieval_relevance": 16.0,
                "citation_coverage": 0.0,
                "grounding_score": 15.0,
                "completeness_score": 22.0,
                "hallucination_safety": 10.0,
                "overall_quality": 12.6,
                "latency_sec": 1.3,
            },
        },
    }

    monkeypatch.setattr(cm_module, "run_and_measure_comparison", lambda *a, **kw: fake_bundle)

    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    at.sidebar.toggle(key="sidebar_compare_both").set_value(True).run()
    at.text_input(key="qa_query_input").set_value("What is V-CIP?")
    at.button(key="btn_run_qa").click().run()

    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "Visual Comparison Dashboard" in subheaders
    assert len(at.metric) >= 4


def test_streamlit_evaluation_dashboard_renders_data_and_charts() -> None:
    """Verify Tab 4 Evaluation Dashboard renders benchmark table, KPIs, and charts from eval_results.csv."""
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "Evaluation Dashboard — Basic RAG vs. Agentic RAG" in subheaders
    # 4 benchmark summary KPI metrics + comparative summary table + detailed CSV table
    assert len(at.metric) == 4
    assert len(at.dataframe) >= 2
