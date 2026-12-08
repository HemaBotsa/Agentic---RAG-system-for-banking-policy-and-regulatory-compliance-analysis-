"""Module 4: Streamlit RegTech UI for Banking Policy & Regulatory Compliance AI."""

import sys
import tempfile
from pathlib import Path

# Ensure the repository root is on sys.path when launched via `streamlit run frontend/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from backend.src.agent_graph import run_agentic_rag
from backend.src.comparison_charts import (
    build_benchmark_bar_chart,
    build_capability_radar_chart,
    build_category_comparison_chart,
    build_quality_latency_chart,
    build_scorecard_bar_chart,
    export_comparison_chart_png,
)
from backend.src.comparison_metrics import run_and_measure_comparison
from eval.run_eval import run_benchmark_evaluation
from backend.src.compliance_tools import (
    check_policy_compliance,
    compare_policies,
    export_compliance_report_md,
    export_compliance_report_pdf,
)
from backend.src.config import EVAL_DIR, RBI_POLICIES_DIR, SAMPLE_BANK_POLICIES_DIR
from backend.src.ingest import extract_pdf_pages
from backend.src.rag_baseline import answer_question as run_basic_rag
from backend.src.vectorstore import get_indexed_documents, index_single_pdf

STARTER_QUESTIONS = [
    "What is the RBI periodic KYC updation frequency for high-risk, medium-risk, and low-risk customers?",
    "What is Video KYC (V-CIP) and what are its live verification requirements?",
    "What are the APR and Key Fact Statement rules for digital lending?",
    "What are RBI audit trail and logging requirements for critical IT applications?",
]


def _build_pdf_bytes(title: str, markdown_text: str) -> bytes:
    """Render a Markdown report to PDF in a temporary file and return its bytes."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        export_compliance_report_pdf(title, markdown_text, str(tmp_path))
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def _render_download_buttons(title: str, payload: dict, key_prefix: str) -> None:
    """Render side-by-side Markdown and PDF report download buttons."""
    md_text = export_compliance_report_md(title, payload)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="Download Markdown Report (.md)",
            data=md_text,
            file_name=f"{key_prefix}_report.md",
            mime="text/markdown",
            key=f"{key_prefix}_dl_md",
            width="stretch",
        )
    with col2:
        pdf_bytes = _build_pdf_bytes(title, md_text)
        st.download_button(
            label="Download PDF Report (.pdf)",
            data=pdf_bytes,
            file_name=f"{key_prefix}_report.pdf",
            mime="application/pdf",
            key=f"{key_prefix}_dl_pdf",
            width="stretch",
        )


def _render_status_badge(status: str) -> None:
    """Display a clear evidence status badge."""
    normalized = (status or "").lower()
    if normalized == "strong":
        st.success("Status: Strong Evidence")
    elif normalized == "weak":
        st.warning("Status: Weak Evidence (Retried)")
    elif normalized == "insufficient":
        st.error("Status: Insufficient Evidence")
    else:
        st.info(f"Status: {status}")


def _render_agentic_panel(result: dict, allow_download: bool = True) -> None:
    """Render the Agentic CRAG answer, trace, and source evidence."""
    _render_status_badge(result.get("evidence_status", "insufficient"))
    st.markdown(result.get("final_answer", ""))

    with st.expander("Agent Thinking Trace", expanded=False):
        st.write(
            f"**Detected Intent:** `{result.get('intent', 'qa')}` | "
            f"**Query Rewrites / Retries:** `{result.get('retry_count', 0)}`"
        )
        if result.get("rewritten_query"):
            st.write(f"**Final Search Query:** `{result['rewritten_query']}`")
        for step in result.get("agent_trace", []):
            st.markdown(f"- {step}")

    with st.expander("Source Evidence", expanded=False):
        chunks = result.get("relevant_chunks") or result.get("retrieved_chunks") or []
        if not chunks:
            st.caption("No supporting PDF chunks were selected.")
        for idx, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**{idx}. {chunk['source']} — Page {chunk['page']}** "
                f"(Similarity: `{chunk.get('similarity_score', 0.0):.4f}`)"
            )
            st.caption(chunk["text"])

    if allow_download:
        _render_download_buttons(
            title="RBI Regulatory Q&A Report (Agentic CRAG)",
            payload=result,
            key_prefix="qa_agentic",
        )


def _render_basic_panel(result: dict, allow_download: bool = True) -> None:
    """Render the Basic RAG baseline answer and retrieved source snippets."""
    st.info("Mode: Basic RAG Baseline")
    st.markdown(result.get("answer", ""))

    with st.expander("Source Evidence", expanded=False):
        sources = result.get("sources", [])
        if not sources:
            st.caption("No chunks retrieved.")
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**{idx}. {src['source']} — Page {src['page']}** "
                f"(Similarity: `{src.get('score', 0.0):.4f}`)"
            )
            st.caption(src.get("snippet", ""))

    if allow_download:
        _render_download_buttons(
            title="RBI Regulatory Q&A Report (Basic RAG)",
            payload=result,
            key_prefix="qa_basic",
        )


def render_sidebar() -> tuple[dict[str, int], str, bool]:
    """Render sidebar controls and return indexed docs, selected mode, and compare flag."""
    with st.sidebar:
        st.title("Banking Policy & Regulatory Compliance AI")
        st.caption("Agentic CRAG RegTech Assistant (BCS586)")

        st.subheader("Indexed RBI Policies")
        try:
            indexed_docs = get_indexed_documents()
        except Exception as exc:
            indexed_docs = {}
            st.warning(f"Could not read ChromaDB index: {exc}")

        if indexed_docs:
            total_chunks = sum(indexed_docs.values())
            st.caption(f"{len(indexed_docs)} document(s) | {total_chunks} total chunks")
            for doc_name, count in indexed_docs.items():
                st.markdown(f"- `{doc_name}` — **{count}** chunks")
        else:
            st.info("No PDFs indexed in ChromaDB yet.")

        st.divider()
        st.subheader("Upload New Policy PDF")
        uploaded_pdf = st.file_uploader(
            "Add an RBI PDF to ChromaDB",
            type=["pdf"],
            key="sidebar_pdf_uploader",
        )
        if uploaded_pdf is not None and st.button(
            "Index Uploaded PDF", key="btn_index_pdf", width="stretch"
        ):
            RBI_POLICIES_DIR.mkdir(parents=True, exist_ok=True)
            dest_path = RBI_POLICIES_DIR / Path(uploaded_pdf.name).name
            dest_path.write_bytes(uploaded_pdf.getvalue())
            with st.spinner(f"Indexing {dest_path.name}..."):
                chunk_count = index_single_pdf(dest_path)
            st.success(f"Indexed {dest_path.name} ({chunk_count} chunks).")
            st.rerun()

        st.divider()
        st.subheader("RAG Mode")
        rag_mode = st.radio(
            "Select retrieval workflow",
            ["Agentic RAG (3-Agent CRAG)", "Basic RAG Baseline"],
            index=0,
            key="sidebar_rag_mode",
        )
        compare_both = st.toggle(
            "Compare Agentic vs Basic RAG side-by-side",
            value=False,
            key="sidebar_compare_both",
        )

    return indexed_docs, rag_mode, compare_both


def render_qa_tab(
    indexed_docs: dict[str, int], rag_mode: str, compare_both: bool
) -> None:
    """Tab 1: Regulatory Q&A with starter questions, traces, and downloads."""
    st.subheader("Regulatory Q&A")
    st.caption("Ask RBI regulatory questions grounded in official Master Directions.")

    st.markdown("**Sample Starter Questions:**")
    btn_cols = st.columns(2)
    for idx, starter in enumerate(STARTER_QUESTIONS):
        with btn_cols[idx % 2]:
            if st.button(starter, key=f"starter_q_{idx}", width="stretch"):
                st.session_state["qa_query_input"] = starter
                st.session_state["trigger_qa"] = True

    col_q, col_f = st.columns([3, 1])
    with col_q:
        query = st.text_input(
            "Enter your banking compliance or regulatory question",
            key="qa_query_input",
            placeholder="e.g., What is Video KYC V-CIP?",
        )
    with col_f:
        filter_options = ["All Indexed Policies"] + list(indexed_docs.keys())
        selected_source = st.selectbox(
            "Filter by RBI PDF",
            filter_options,
            index=0,
            key="qa_source_filter",
        )

    source_filter = None if selected_source == "All Indexed Policies" else selected_source
    run_clicked = st.button("Ask Compliance AI", type="primary", key="btn_run_qa")

    if run_clicked or st.session_state.pop("trigger_qa", False):
        if not query.strip():
            st.warning("Please enter a regulatory question first.")
        else:
            with st.spinner("Analyzing RBI regulatory documents..."):
                if compare_both:
                    comparison_bundle = run_and_measure_comparison(
                        query, source_filter=source_filter
                    )
                    st.session_state["qa_last_result"] = {
                        "mode": "both",
                        "agentic": comparison_bundle["agentic"],
                        "basic": comparison_bundle["basic"],
                        "metrics": comparison_bundle["metrics"],
                    }
                    history = st.session_state.setdefault("comparison_history", [])
                    history.append(comparison_bundle["metrics"])
                elif rag_mode == "Agentic RAG (3-Agent CRAG)":
                    st.session_state["qa_last_result"] = {
                        "mode": "agentic",
                        "agentic": run_agentic_rag(query, source_filter=source_filter),
                    }
                else:
                    basic_res = run_basic_rag(query, source_filter=source_filter)
                    basic_res["query"] = query
                    st.session_state["qa_last_result"] = {
                        "mode": "basic",
                        "basic": basic_res,
                    }

    last_res = st.session_state.get("qa_last_result")
    if last_res:
        if last_res["mode"] == "both":
            left, right = st.columns(2)
            with left:
                st.markdown("#### Agentic RAG (3-Agent CRAG)")
                _render_agentic_panel(last_res["agentic"])
            with right:
                st.markdown("#### Basic RAG Baseline")
                _render_basic_panel(last_res["basic"])
            if "metrics" in last_res:
                _render_visual_comparison_dashboard(last_res["metrics"])
        elif last_res["mode"] == "agentic":
            _render_agentic_panel(last_res["agentic"])
        else:
            _render_basic_panel(last_res["basic"])


def _render_visual_comparison_dashboard(metrics_bundle: dict) -> None:
    """Render KPI delta badges, 3 interactive Plotly charts, and PNG report download."""
    basic = metrics_bundle["basic"]
    agentic = metrics_bundle["agentic"]
    deltas = metrics_bundle["deltas"]
    query = metrics_bundle.get("query", "")

    st.divider()
    st.subheader("Visual Comparison Dashboard")
    st.caption(
        "Real computed quality, citation grounding, and latency metrics comparing "
        "Basic RAG (Slate Grey) vs. Agentic CRAG (Cobalt Blue)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Overall Quality",
        f"{agentic['overall_quality']:.1f}%",
        delta=f"{deltas['overall_quality']:+.1f}% vs Basic",
    )
    k2.metric(
        "Faithfulness / Grounding",
        f"{agentic['grounding_score']:.1f}%",
        delta=f"{deltas['grounding_score']:+.1f}%",
    )
    k3.metric(
        "Citation Coverage",
        f"{agentic['citation_coverage']:.1f}%",
        delta=f"{deltas['citation_coverage']:+.1f}%",
    )
    k4.metric(
        "Response Latency",
        f"{agentic['latency_sec']:.2f}s",
        delta=f"{deltas['latency_sec']:+.2f}s ({agentic['retry_count']} retries)",
        delta_color="inverse",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_scorecard_bar_chart(basic, agentic),
            width="stretch",
            key="cmp_scorecard_bar",
        )
    with c2:
        st.plotly_chart(
            build_capability_radar_chart(basic, agentic),
            width="stretch",
            key="cmp_capability_radar",
        )

    st.plotly_chart(
        build_quality_latency_chart(basic, agentic),
        width="stretch",
        key="cmp_quality_latency",
    )

    png_bytes = export_comparison_chart_png(basic, agentic, query)
    st.download_button(
        label="Download Comparison Graph (PNG)",
        data=png_bytes,
        file_name="basic_vs_agentic_comparison.png",
        mime="image/png",
        key="btn_download_comparison_png",
        width="stretch",
    )


def _style_compliance_cell(val: str) -> str:
    """Return CSS background/text color for compliance status and risk levels."""
    styles = {
        "Compliant": "background-color: #d1fae5; color: #065f46; font-weight: 600;",
        "Low": "background-color: #d1fae5; color: #065f46; font-weight: 600;",
        "Partially Compliant": "background-color: #fef3c7; color: #92400e; font-weight: 600;",
        "Medium": "background-color: #fef3c7; color: #92400e; font-weight: 600;",
        "Gap Detected": "background-color: #fee2e2; color: #991b1b; font-weight: 600;",
        "High": "background-color: #fee2e2; color: #991b1b; font-weight: 600;",
    }
    return styles.get(str(val), "")


def render_compliance_tab(indexed_docs: dict[str, int]) -> None:
    """Tab 2: Internal Bank Policy Compliance Checker with scorecard and exports."""
    st.subheader("Policy Compliance Checker")
    st.caption("Audit an internal bank policy (.txt or .pdf) against RBI directives.")

    sample_file = SAMPLE_BANK_POLICIES_DIR / "sample_bank_kyc_policy.txt"
    col_u, col_s = st.columns([2, 1])
    with col_u:
        uploaded_policy = st.file_uploader(
            "Upload Internal Bank Policy (.txt or .pdf)",
            type=["txt", "pdf"],
            key="compliance_uploader",
        )
    with col_s:
        st.write("")
        st.write("")
        if sample_file.is_file() and st.button(
            "Load Sample Bank KYC Policy", key="btn_load_sample_kyc", width="stretch"
        ):
            st.session_state["compliance_policy_text"] = sample_file.read_text(
                encoding="utf-8"
            )

    if uploaded_policy is not None:
        if uploaded_policy.name.lower().endswith(".txt"):
            st.session_state["compliance_policy_text"] = uploaded_policy.getvalue().decode(
                "utf-8", errors="replace"
            )
        else:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded_policy.getvalue())
                tmp_path = Path(tmp.name)
            try:
                pages = extract_pdf_pages(tmp_path)
                st.session_state["compliance_policy_text"] = "\n\n".join(
                    p["text"] for p in pages
                )
            finally:
                tmp_path.unlink(missing_ok=True)

    policy_text = st.text_area(
        "Internal Policy Text",
        height=200,
        key="compliance_policy_text",
        placeholder="Paste your internal bank SOP/policy clauses here or load the sample KYC policy...",
    )

    reg_options = ["All Indexed Policies"] + list(indexed_docs.keys())
    default_idx = (
        reg_options.index("rbi_kyc_master_direction.pdf")
        if "rbi_kyc_master_direction.pdf" in reg_options
        else 0
    )
    selected_reg = st.selectbox(
        "Target RBI Reference Document",
        reg_options,
        index=default_idx,
        key="compliance_regulator_select",
    )
    regulator_doc = None if selected_reg == "All Indexed Policies" else selected_reg

    if st.button("Run Compliance Audit", type="primary", key="btn_run_compliance"):
        if not policy_text.strip():
            st.warning("Please upload or paste a policy document first.")
        else:
            with st.spinner("Auditing policy clauses against RBI regulations..."):
                audit_result = check_policy_compliance(
                    policy_text=policy_text,
                    regulator_doc=regulator_doc,
                )
                st.session_state["last_audit_result"] = audit_result

    audit = st.session_state.get("last_audit_result")
    if audit:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Clauses", audit["total_clauses"])
        k2.metric("Compliant", audit["compliant_count"])
        k3.metric("Partially Compliant", audit["partial_count"])
        k4.metric("Gaps Detected", audit["gap_count"])

        df = pd.DataFrame(audit["findings"])
        if not df.empty:
            styled_df = df.style.map(
                _style_compliance_cell, subset=["status", "risk_level"]
            )
            st.dataframe(styled_df, width="stretch", hide_index=True)

        _render_download_buttons(
            title="Internal Bank Policy Compliance Audit Report",
            payload=audit,
            key_prefix="compliance_audit",
        )


def render_comparison_tab(indexed_docs: dict[str, int]) -> None:
    """Tab 3: Side-by-side comparison across two indexed RBI documents."""
    st.subheader("Policy Comparison")
    st.caption("Compare regulatory obligations across two indexed RBI policy documents.")

    doc_names = list(indexed_docs.keys())
    if len(doc_names) < 2:
        st.info("Index at least 2 RBI policy PDFs in ChromaDB to compare documents.")
        return

    c1, c2 = st.columns(2)
    with c1:
        doc_a = st.selectbox("Document A", doc_names, index=0, key="cmp_doc_a")
    with c2:
        doc_b = st.selectbox("Document B", doc_names, index=1, key="cmp_doc_b")

    topic = st.text_input(
        "Topic to Compare",
        value="customer verification and third-party outsourcing",
        key="cmp_topic",
        placeholder="e.g., customer verification, third-party outsourcing, audit trails",
    )

    if st.button("Compare Policies", type="primary", key="btn_run_compare"):
        if not topic.strip():
            st.warning("Please enter a comparison topic.")
        elif doc_a == doc_b:
            st.warning("Please choose two different documents to compare.")
        else:
            with st.spinner(f"Comparing {doc_a} and {doc_b}..."):
                st.session_state["last_cmp_result"] = compare_policies(
                    topic=topic,
                    doc_a=doc_a,
                    doc_b=doc_b,
                )

    cmp_res = st.session_state.get("last_cmp_result")
    if cmp_res:
        st.markdown(cmp_res.get("comparison_markdown", ""))

        citations = cmp_res.get("citations", [])
        if citations:
            with st.expander("Retrieved Citations Table", expanded=False):
                st.dataframe(pd.DataFrame(citations), width="stretch", hide_index=True)

        _render_download_buttons(
            title=f"RBI Policy Comparison - {cmp_res.get('topic', '')}",
            payload=cmp_res,
            key_prefix="policy_comparison",
        )


def _build_aggregate_summary_table(
    basic_means: dict, agentic_means: dict
) -> pd.DataFrame:
    """Build a side-by-side Basic vs. Agentic RAG comparison dataframe."""
    rows = [
        ("Retrieval Relevance (%)", "retrieval_relevance", "%"),
        ("Citation Coverage (%)", "citation_coverage", "%"),
        ("Faithfulness / Grounding (%)", "grounding_score", "%"),
        ("Completeness (%)", "completeness_score", "%"),
        ("Hallucination Safety (%)", "hallucination_safety", "%"),
        ("Overall Quality (%)", "overall_quality", "%"),
        ("Avg Response Latency (s)", "latency_sec", "s"),
        ("Avg Query Retries", "retry_count", ""),
    ]
    records = []
    for label, key, unit in rows:
        b_val = float(basic_means.get(key, 0.0))
        a_val = float(agentic_means.get(key, 0.0))
        delta = a_val - b_val
        records.append(
            {
                "Metric": label,
                "Basic RAG": f"{b_val:.2f}{unit}" if key in ("latency_sec", "retry_count") else f"{b_val:.1f}{unit}",
                "Agentic RAG (CRAG)": f"{a_val:.2f}{unit}" if key in ("latency_sec", "retry_count") else f"{a_val:.1f}{unit}",
                "Improvement (Delta)": f"{delta:+.2f}{unit}" if key in ("latency_sec", "retry_count") else f"{delta:+.1f}{unit}",
            }
        )
    return pd.DataFrame(records)


def render_eval_tab() -> None:
    """Tab 4: Evaluation Dashboard showing Basic vs. Agentic RAG data & visual graphs."""
    st.subheader("Evaluation Dashboard — Basic RAG vs. Agentic RAG")
    st.caption(
        "Quantitative & visual comparison of Basic RAG vs. Agentic CRAG across "
        "benchmark queries (`eval/eval_results.csv`) and live session queries."
    )

    eval_csv = EVAL_DIR / "eval_results.csv"

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        if st.button(
            "Run / Refresh Benchmark Evaluation",
            type="primary",
            key="btn_run_benchmark",
            width="stretch",
        ):
            with st.spinner("Running 5-question banking benchmark (Basic vs. Agentic RAG)..."):
                run_benchmark_evaluation(output_csv=eval_csv)
            st.success("Benchmark complete! Saved updated results to `eval/eval_results.csv`.")
            st.rerun()
    with col_info:
        if eval_csv.is_file():
            st.caption(f"Loaded benchmark data from `{eval_csv.name}`.")

    if eval_csv.is_file():
        df = pd.read_csv(eval_csv)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()

        if "mode" in df.columns and numeric_cols:
            grouped = df.groupby("mode", sort=False)[numeric_cols].mean()
            basic_row = next(
                (grouped.loc[idx].to_dict() for idx in grouped.index if "basic" in str(idx).lower()),
                {},
            )
            agentic_row = next(
                (grouped.loc[idx].to_dict() for idx in grouped.index if "agentic" in str(idx).lower()),
                {},
            )

            if basic_row and agentic_row:
                st.markdown("### Benchmark Performance Summary")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric(
                    "Overall Quality (Agentic)",
                    f"{agentic_row.get('overall_quality', 0.0):.1f}%",
                    delta=f"{agentic_row.get('overall_quality', 0.0) - basic_row.get('overall_quality', 0.0):+.1f}% vs Basic",
                )
                k2.metric(
                    "Faithfulness / Grounding",
                    f"{agentic_row.get('grounding_score', 0.0):.1f}%",
                    delta=f"{agentic_row.get('grounding_score', 0.0) - basic_row.get('grounding_score', 0.0):+.1f}%",
                )
                k3.metric(
                    "Citation Coverage",
                    f"{agentic_row.get('citation_coverage', 0.0):.1f}%",
                    delta=f"{agentic_row.get('citation_coverage', 0.0) - basic_row.get('citation_coverage', 0.0):+.1f}%",
                )
                k4.metric(
                    "Avg Latency",
                    f"{agentic_row.get('latency_sec', 0.0):.2f}s",
                    delta=f"{agentic_row.get('latency_sec', 0.0) - basic_row.get('latency_sec', 0.0):+.2f}s",
                    delta_color="inverse",
                )

                st.markdown("#### 1. Comparative Metrics Table (Data Form)")
                summary_df = _build_aggregate_summary_table(basic_row, agentic_row)
                st.dataframe(summary_df, width="stretch", hide_index=True)

                st.markdown("#### 2. Visual Performance Comparison (Graphical Form)")
                bench_fig = build_benchmark_bar_chart(df)
                if bench_fig is not None:
                    st.plotly_chart(bench_fig, width="stretch", key="eval_benchmark_bar")

                g1, g2 = st.columns(2)
                with g1:
                    st.plotly_chart(
                        build_capability_radar_chart(basic_row, agentic_row),
                        width="stretch",
                        key="eval_benchmark_radar",
                    )
                with g2:
                    st.plotly_chart(
                        build_quality_latency_chart(basic_row, agentic_row),
                        width="stretch",
                        key="eval_benchmark_tradeoff",
                    )

                cat_fig = build_category_comparison_chart(df)
                if cat_fig is not None:
                    st.plotly_chart(cat_fig, width="stretch", key="eval_category_bar")

                dl1, dl2 = st.columns(2)
                with dl1:
                    png_bytes = export_comparison_chart_png(
                        basic_row, agentic_row, "RBI Banking Policy Benchmark (5 Scenarios)"
                    )
                    st.download_button(
                        "Download Benchmark Graph (PNG)",
                        data=png_bytes,
                        file_name="benchmark_basic_vs_agentic.png",
                        mime="image/png",
                        key="btn_dl_eval_png",
                        width="stretch",
                    )
                with dl2:
                    st.download_button(
                        "Download Benchmark Data (CSV)",
                        data=df.to_csv(index=False),
                        file_name="eval_results.csv",
                        mime="text/csv",
                        key="btn_dl_eval_csv",
                        width="stretch",
                    )

        with st.expander("Detailed Per-Question Benchmark Data (CSV)", expanded=True):
            st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info(
            "No benchmark results found at `eval/eval_results.csv` yet. "
            "Click **Run / Refresh Benchmark Evaluation** above to generate real comparison metrics and charts."
        )

    session_history = st.session_state.get("comparison_history", [])
    if session_history:
        st.divider()
        st.markdown("### Live Session Side-by-Side Comparison Log")
        session_rows = []
        for item in session_history:
            for mode_key, label in (("basic", "Basic RAG"), ("agentic", "Agentic RAG (CRAG)")):
                m = item[mode_key]
                session_rows.append(
                    {
                        "mode": label,
                        "query": item["query"],
                        "retrieval_relevance": m["retrieval_relevance"],
                        "citation_coverage": m["citation_coverage"],
                        "grounding_score": m["grounding_score"],
                        "completeness_score": m["completeness_score"],
                        "hallucination_safety": m["hallucination_safety"],
                        "overall_quality": m["overall_quality"],
                        "latency_sec": m["latency_sec"],
                        "retry_count": m["retry_count"],
                    }
                )
        session_df = pd.DataFrame(session_rows)
        st.dataframe(session_df, width="stretch", hide_index=True)
        sess_fig = build_benchmark_bar_chart(session_df)
        if sess_fig is not None:
            sess_fig.update_layout(title="Live Session Average — Basic RAG vs. Agentic RAG")
            st.plotly_chart(sess_fig, width="stretch", key="eval_session_bar")


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="Banking Policy & Regulatory Compliance AI",
        page_icon="🏛️",
        layout="wide",
    )

    indexed_docs, rag_mode, compare_both = render_sidebar()

    st.title("Agentic RAG for Banking Policy & Regulatory Compliance")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Regulatory Q&A",
            "Policy Compliance Checker",
            "Policy Comparison",
            "Evaluation Dashboard",
        ]
    )

    with tab1:
        render_qa_tab(indexed_docs, rag_mode, compare_both)
    with tab2:
        render_compliance_tab(indexed_docs)
    with tab3:
        render_comparison_tab(indexed_docs)
    with tab4:
        render_eval_tab()


if __name__ == "__main__":
    main()
