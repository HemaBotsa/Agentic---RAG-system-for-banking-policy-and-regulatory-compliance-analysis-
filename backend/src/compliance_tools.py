"""Compliance Analysis, Policy Comparison, and Report Export Tools.

Builds on top of ChromaDB retrieval (`src/vectorstore.py`) and the LLM wrapper
(`src/llm.py`) to provide:
  1. `check_policy_compliance`: Clause-by-clause gap analysis against RBI rules.
  2. `compare_policies`: Side-by-side regulatory comparison across two RBI PDFs.
  3. `export_compliance_report_md` & `export_compliance_report_pdf`: Clean report exports.
"""

import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

from backend.src.config import SAMPLE_BANK_POLICIES_DIR
from backend.src.llm import generate_text
from backend.src.vectorstore import search_policies

VALID_STATUSES = ("Compliant", "Partially Compliant", "Gap Detected")
VALID_RISK_LEVELS = ("Low", "Medium", "High")


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown fences around LLM JSON output."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_clauses(policy_text: str) -> list[str]:
    """Split an internal bank policy into 4-8 concise testable clauses."""
    prompt = (
        "You are a banking compliance analyst.\n"
        "Extract 4 to 8 key actionable policy clauses/requirements from the internal "
        "bank policy below so each clause can be checked against RBI regulations.\n"
        "Return ONLY a JSON array of strings (no markdown, no extra text).\n\n"
        f"Policy Text:\n{policy_text}\n\n"
        "JSON Array:"
    )

    try:
        raw = generate_text(prompt, temperature=0.1)
        parsed = json.loads(_strip_json_fences(raw))
        if isinstance(parsed, list):
            clauses = [str(item).strip() for item in parsed if str(item).strip()]
            if 1 <= len(clauses) <= 8:
                return clauses
            if len(clauses) > 8:
                return clauses[:8]
    except Exception:
        pass

    # Deterministic fallback: split by non-empty paragraphs/lines if JSON fails.
    lines = [
        line.strip()
        for line in policy_text.splitlines()
        if len(line.strip()) > 35
    ]
    return lines[:8] if lines else [policy_text.strip()]


def _evaluate_clause(
    clause: str,
    evidence_chunks: list[dict],
) -> dict:
    """Compare one internal policy clause against retrieved RBI passages."""
    if not evidence_chunks:
        return {
            "clause_summary": clause[:160],
            "status": "Partially Compliant",
            "risk_level": "Medium",
            "explanation": "No directly matching RBI clause was retrieved for verification.",
            "remediation_suggestion": "Review manually against the relevant RBI Master Direction.",
            "citation": "[No RBI citation retrieved]",
        }

    evidence_text = "\n\n".join(
        f"[{c['source']}, Page {c['page']}]\n{c['text']}"
        for c in evidence_chunks
    )
    default_citation = (
        f"[{evidence_chunks[0]['source']}, Page {evidence_chunks[0]['page']}]"
    )

    prompt = (
        "You are an RBI regulatory compliance auditor.\n"
        "Compare the Internal Bank Policy Clause against the Official RBI Evidence.\n"
        "Return ONLY a JSON object with these exact keys:\n"
        '  "clause_summary": short 1-sentence summary of the internal clause,\n'
        '  "status": one of "Compliant", "Partially Compliant", or "Gap Detected",\n'
        '  "risk_level": one of "Low", "Medium", or "High",\n'
        '  "explanation": concise comparison explaining compliance or the exact gap,\n'
        '  "remediation_suggestion": concrete fix if there is a gap, else "No change required.",\n'
        '  "citation": exact RBI reference formatted as [Document, Page X]\n\n'
        f"Internal Bank Policy Clause:\n{clause}\n\n"
        f"Official RBI Evidence:\n{evidence_text}\n\n"
        "JSON:"
    )

    try:
        raw = generate_text(prompt, temperature=0.1)
        data = json.loads(_strip_json_fences(raw))
        status = data.get("status", "Partially Compliant")
        if status not in VALID_STATUSES:
            status = "Partially Compliant"
        risk_level = data.get("risk_level", "Medium")
        if risk_level not in VALID_RISK_LEVELS:
            risk_level = "Medium"

        return {
            "clause_summary": str(data.get("clause_summary") or clause[:160]),
            "status": status,
            "risk_level": risk_level,
            "explanation": str(data.get("explanation") or "Evaluated against RBI norms."),
            "remediation_suggestion": str(
                data.get("remediation_suggestion") or "Review clause against RBI directive."
            ),
            "citation": str(data.get("citation") or default_citation),
        }
    except Exception as exc:
        return {
            "clause_summary": clause[:160],
            "status": "Partially Compliant",
            "risk_level": "Medium",
            "explanation": f"Automated clause evaluation fell back due to parse/API error: {exc}",
            "remediation_suggestion": "Verify this clause manually against the cited RBI page.",
            "citation": default_citation,
        }


def check_policy_compliance(
    policy_text: str,
    regulator_doc: str | None = None,
) -> dict:
    """Analyze an internal bank policy clause-by-clause against RBI regulations."""
    if not policy_text or not policy_text.strip():
        raise ValueError("policy_text must not be empty.")

    clauses = _extract_clauses(policy_text)
    findings: list[dict] = []

    for clause in clauses:
        evidence = search_policies(
            query=clause,
            top_k=4,
            source_filter=regulator_doc,
        )
        findings.append(_evaluate_clause(clause, evidence))

    compliant_count = sum(1 for f in findings if f["status"] == "Compliant")
    partial_count = sum(1 for f in findings if f["status"] == "Partially Compliant")
    gap_count = sum(1 for f in findings if f["status"] == "Gap Detected")
    total_clauses = len(findings)

    summary = {
        "total_clauses": total_clauses,
        "compliant_count": compliant_count,
        "partial_count": partial_count,
        "gap_count": gap_count,
    }

    return {
        "findings": findings,
        "summary": summary,
        "total_clauses": total_clauses,
        "compliant_count": compliant_count,
        "partial_count": partial_count,
        "gap_count": gap_count,
        "regulator_doc": regulator_doc,
        "analyzed_preview": policy_text.strip()[:300],
    }


def compare_policies(topic: str, doc_a: str, doc_b: str) -> dict:
    """Retrieve passages on `topic` from two RBI docs and generate a comparison."""
    if not topic or not topic.strip():
        raise ValueError("topic must not be empty.")

    passages_a = search_policies(query=topic, top_k=4, source_filter=doc_a)
    passages_b = search_policies(query=topic, top_k=4, source_filter=doc_b)

    block_a = (
        "\n\n".join(
            f"[{p['source']}, Page {p['page']}]\n{p['text']}" for p in passages_a
        )
        or f"No passages found in {doc_a}."
    )
    block_b = (
        "\n\n".join(
            f"[{p['source']}, Page {p['page']}]\n{p['text']}" for p in passages_b
        )
        or f"No passages found in {doc_b}."
    )

    prompt = (
        "You are an RBI banking regulatory analyst.\n"
        f"Compare how '{doc_a}' and '{doc_b}' address the topic: '{topic}'.\n"
        "Structure your response in Markdown with these exact sections:\n"
        "### Side-by-Side Summary\n"
        "### Key Similarities\n"
        "### Key Differences\n"
        "### Stricter Requirements\n"
        "Cite every point inline as [Document, Page X] using ONLY the retrieved text below.\n\n"
        f"--- Passages from {doc_a} ---\n{block_a}\n\n"
        f"--- Passages from {doc_b} ---\n{block_b}\n\n"
        "Comparison Report:"
    )

    try:
        comparison_markdown = generate_text(prompt, temperature=0.1)
    except Exception as exc:
        comparison_markdown = f"Error generating comparison: {exc}"

    seen_citations: dict[tuple[str, int], dict] = {}
    for chunk in passages_a + passages_b:
        key = (chunk["source"], int(chunk["page"]))
        if key not in seen_citations:
            seen_citations[key] = {
                "source": chunk["source"],
                "page": int(chunk["page"]),
                "score": float(chunk.get("similarity_score", 0.0)),
            }

    return {
        "topic": topic,
        "doc_a": doc_a,
        "doc_b": doc_b,
        "comparison_markdown": comparison_markdown,
        "sources_a": passages_a,
        "sources_b": passages_b,
        "citations": list(seen_citations.values()),
    }


def export_compliance_report_md(title: str, findings_or_answer: dict) -> str:
    """Format compliance findings, policy comparisons, or RAG answers as Markdown."""
    today = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# {title}",
        "",
        f"**Generated Date:** {today}",
        "",
    ]

    # Case 1: Clause-by-clause compliance audit output
    if "findings" in findings_or_answer:
        summary = findings_or_answer.get("summary", findings_or_answer)
        regulator = findings_or_answer.get("regulator_doc") or "All Indexed RBI Policies"
        preview = findings_or_answer.get("analyzed_preview", "")

        lines.extend(
            [
                f"**Regulatory Reference:** {regulator}",
                "",
                "## Compliance Scorecard",
                "",
                f"- **Total Clauses Analyzed:** {summary.get('total_clauses', 0)}",
                f"- **Compliant:** {summary.get('compliant_count', 0)}",
                f"- **Partially Compliant:** {summary.get('partial_count', 0)}",
                f"- **Gap Detected:** {summary.get('gap_count', 0)}",
                "",
            ]
        )
        if preview:
            lines.extend(["## Analyzed Policy Excerpt", "", preview, ""])

        lines.extend(["## Risk Findings", ""])
        citations_seen: list[str] = []
        for idx, item in enumerate(findings_or_answer["findings"], start=1):
            cit = item.get("citation", "")
            if cit and cit not in citations_seen:
                citations_seen.append(cit)
            lines.extend(
                [
                    f"### {idx}. {item.get('clause_summary', 'Policy Clause')}",
                    f"- **Status:** {item.get('status')} | **Risk Level:** {item.get('risk_level')}",
                    f"- **Explanation:** {item.get('explanation')}",
                    f"- **Remediation:** {item.get('remediation_suggestion')}",
                    f"- **Citation:** {cit}",
                    "",
                ]
            )

        lines.extend(["## Source Citations", ""])
        for cit in citations_seen:
            lines.append(f"- {cit}")
        return "\n".join(lines).strip() + "\n"

    # Case 2: Side-by-side policy comparison output
    if "comparison_markdown" in findings_or_answer:
        lines.extend(
            [
                f"**Comparison Topic:** {findings_or_answer.get('topic', '')}",
                f"**Documents:** {findings_or_answer.get('doc_a')} vs. {findings_or_answer.get('doc_b')}",
                "",
                findings_or_answer["comparison_markdown"],
                "",
                "## Source Citations",
                "",
            ]
        )
        for cit in findings_or_answer.get("citations", []):
            lines.append(f"- [{cit['source']}, Page {cit['page']}]")
        return "\n".join(lines).strip() + "\n"

    # Case 3: Agentic RAG or Basic RAG Q&A output
    query = findings_or_answer.get("original_query") or findings_or_answer.get("query", "N/A")
    answer = findings_or_answer.get("final_answer") or findings_or_answer.get("answer", "")
    status = findings_or_answer.get("evidence_status")

    lines.extend([f"**Analyzed Query:** {query}", ""])
    if status:
        lines.extend([f"**Evidence Status:** {status}", ""])
    lines.extend(["## Findings & Answer", "", answer, "", "## Source Citations", ""])
    for cit in findings_or_answer.get("citations") or findings_or_answer.get("sources", []):
        lines.append(f"- [{cit['source']}, Page {cit['page']}]")
    return "\n".join(lines).strip() + "\n"


def _latin1_safe(text: str) -> str:
    """Replace common Unicode punctuation with Latin-1 equivalents for core PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u20b9": "Rs.",
        "\u00a0": " ",
    }
    for src, target in replacements.items():
        text = text.replace(src, target)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_compliance_report_pdf(
    title: str,
    markdown_text: str,
    output_path: str,
) -> str:
    """Render a Markdown compliance report into a formatted PDF using `fpdf2`."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header banner
    pdf.set_font("Helvetica", style="B", size=15)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 8, _latin1_safe(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_draw_color(180, 180, 180)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(4)

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue

        # Strip simple inline Markdown bold markers (**text**) for clean PDF reading.
        clean_line = _latin1_safe(line.replace("**", ""))
        pdf.set_x(pdf.l_margin)

        if clean_line.startswith("# "):
            continue  # Main title already rendered at the top
        if clean_line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=12)
            pdf.multi_cell(pdf.epw, 7, clean_line[3:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif clean_line.startswith("### "):
            pdf.ln(1)
            pdf.set_font("Helvetica", style="B", size=10.5)
            pdf.multi_cell(pdf.epw, 6, clean_line[4:], new_x="LMARGIN", new_y="NEXT")
        elif clean_line.startswith("- ") or clean_line.startswith("* "):
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(pdf.epw, 5.5, f"  * {clean_line[2:]}", new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(pdf.epw, 5.5, clean_line, new_x="LMARGIN", new_y="NEXT")

    pdf.output(str(dest))
    return str(dest)


def main() -> None:
    """CLI end-to-end test using the sample internal bank KYC policy."""
    sample_path = SAMPLE_BANK_POLICIES_DIR / "sample_bank_kyc_policy.txt"
    policy_text = sample_path.read_text(encoding="utf-8")

    print("=== 1. Policy Compliance Check ===")
    audit = check_policy_compliance(
        policy_text=policy_text,
        regulator_doc="rbi_kyc_master_direction.pdf",
    )
    print("Scorecard:", audit["summary"])
    for idx, finding in enumerate(audit["findings"], start=1):
        print(
            f"  {idx}. [{finding['status']} | Risk: {finding['risk_level']}] "
            f"{finding['clause_summary']} -> {finding['citation']}"
        )

    print("\n=== 2. Policy Comparison ===")
    comparison = compare_policies(
        topic="audit trail and data governance requirements",
        doc_a="rbi_it_governance_2023.pdf",
        doc_b="rbi_digital_lending_2025.pdf",
    )
    print(comparison["comparison_markdown"][:600], "...\n")

    print("=== 3. Export Markdown & PDF Reports ===")
    md_report = export_compliance_report_md(
        title="Apex National Bank - KYC Compliance Audit Report",
        findings_or_answer=audit,
    )
    temp_dir = Path(tempfile.gettempdir())
    md_path = temp_dir / "sample_compliance_report.md"
    pdf_path = temp_dir / "sample_compliance_report.pdf"
    md_path.write_text(md_report, encoding="utf-8")
    saved_pdf = export_compliance_report_pdf(
        title="Apex National Bank - KYC Compliance Audit Report",
        markdown_text=md_report,
        output_path=str(pdf_path),
    )
    print(f"Markdown saved to: {md_path} ({len(md_report)} chars)")
    print(f"PDF saved to:      {saved_pdf} ({Path(saved_pdf).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
