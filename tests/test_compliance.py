"""Unit tests for `backend/src/compliance_tools.py`."""

import json
from pathlib import Path
import pymupdf
import pytest

import backend.src.compliance_tools as ct_module


def test_check_policy_compliance_computes_scorecard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clause extraction, per-clause evaluation, and summary scorecard counts."""
    clauses = [
        "No anonymous accounts shall be opened.",
        "High-risk KYC is updated every 5 years.",
        "Records are kept for 2 years after closure.",
        "Suspicious transactions are reported to FIU-IND.",
    ]

    def fake_llm(prompt: str, temperature: float = 0.1) -> str:
        if "Extract 4 to 8" in prompt:
            return json.dumps(clauses)
        if "5 years" in prompt:
            return json.dumps(
                {
                    "clause_summary": "High-risk KYC every 5 years",
                    "status": "Gap Detected",
                    "risk_level": "High",
                    "explanation": "RBI requires high-risk KYC updation at least every 2 years.",
                    "remediation_suggestion": "Change frequency to 2 years.",
                    "citation": "[rbi_kyc_master_direction.pdf, Page 39]",
                }
            )
        if "2 years after closure" in prompt:
            return json.dumps(
                {
                    "clause_summary": "Record retention 2 years",
                    "status": "Gap Detected",
                    "risk_level": "High",
                    "explanation": "RBI mandates at least 5 years retention.",
                    "remediation_suggestion": "Increase retention to 5 years.",
                    "citation": "[rbi_kyc_master_direction.pdf, Page 57]",
                }
            )
        return json.dumps(
            {
                "clause_summary": "Standard KYC control",
                "status": "Compliant",
                "risk_level": "Low",
                "explanation": "Matches RBI KYC Master Direction.",
                "remediation_suggestion": "No change required.",
                "citation": "[rbi_kyc_master_direction.pdf, Page 10]",
            }
        )

    monkeypatch.setattr(ct_module, "generate_text", fake_llm)
    monkeypatch.setattr(
        ct_module,
        "search_policies",
        lambda **kwargs: [
            {
                "text": "Official RBI directive text.",
                "source": "rbi_kyc_master_direction.pdf",
                "page": 39,
                "similarity_score": 0.72,
            }
        ],
    )

    result = ct_module.check_policy_compliance(
        "Sample policy text",
        regulator_doc="rbi_kyc_master_direction.pdf",
    )

    assert result["total_clauses"] == 4
    assert result["compliant_count"] == 2
    assert result["partial_count"] == 0
    assert result["gap_count"] == 2
    assert len(result["findings"]) == 4


def test_compare_policies_retrieves_both_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compare_policies queries both docs with source_filter and cites both."""
    filters_seen: list[str | None] = []

    def fake_search(query: str, top_k: int = 4, source_filter=None) -> list[dict]:
        filters_seen.append(source_filter)
        return [
            {
                "text": f"Rule from {source_filter}",
                "source": source_filter,
                "page": 5,
                "similarity_score": 0.65,
            }
        ]

    monkeypatch.setattr(ct_module, "search_policies", fake_search)
    monkeypatch.setattr(
        ct_module,
        "generate_text",
        lambda prompt, temperature=0.1: "### Side-by-Side Summary\nComparison [doc_a.pdf, Page 5] vs [doc_b.pdf, Page 5].",
    )

    res = ct_module.compare_policies("audit trails", "doc_a.pdf", "doc_b.pdf")

    assert filters_seen == ["doc_a.pdf", "doc_b.pdf"]
    assert "Side-by-Side Summary" in res["comparison_markdown"]
    assert len(res["citations"]) == 2


def test_export_compliance_report_md_and_pdf(tmp_path: Path) -> None:
    """Verify Markdown and fpdf2 PDF export generate valid readable files."""
    sample_audit = {
        "regulator_doc": "rbi_kyc_master_direction.pdf",
        "analyzed_preview": "Apex National Bank KYC Policy — Section 3.2",
        "summary": {
            "total_clauses": 1,
            "compliant_count": 0,
            "partial_count": 0,
            "gap_count": 1,
        },
        "findings": [
            {
                "clause_summary": "High-risk KYC every 5 years",
                "status": "Gap Detected",
                "risk_level": "High",
                "explanation": "RBI requires 2 years for high-risk customers — not 5 years.",
                "remediation_suggestion": "Update schedule to 2 years.",
                "citation": "[rbi_kyc_master_direction.pdf, Page 39]",
            }
        ],
    }

    md = ct_module.export_compliance_report_md("KYC Audit Report", sample_audit)
    assert "# KYC Audit Report" in md
    assert "Gap Detected" in md
    assert "[rbi_kyc_master_direction.pdf, Page 39]" in md

    pdf_out = tmp_path / "audit_report.pdf"
    saved = ct_module.export_compliance_report_pdf("KYC Audit Report", md, str(pdf_out))
    assert Path(saved).is_file()
    assert Path(saved).stat().st_size > 500

    with pymupdf.open(saved) as doc:
        text = "".join(page.get_text() for page in doc)
        assert "KYC Audit Report" in text
        assert "Gap Detected" in text
