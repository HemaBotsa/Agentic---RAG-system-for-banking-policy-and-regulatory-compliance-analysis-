"""Unit and workflow tests for Module 3: Agentic CRAG (`backend/src/agent_graph.py`)."""

import pytest

import backend.src.agent_graph as agent_module


def test_agentic_rag_clear_kyc_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """(a) Clear RBI KYC question succeeds on first pass with strong evidence and citations."""
    def fake_llm(prompt: str, temperature: float = 0.1) -> str:
        if "search planner" in prompt.lower():
            return "V-CIP Video based Customer Identification Process RBI KYC"
        if "evidence grader" in prompt.lower():
            return "1: YES\n2: YES"
        return (
            "V-CIP allows remote customer onboarding via live video interaction "
            "[rbi_kyc_master_direction.pdf, Page 18]."
        )

    def fake_search(query: str, top_k: int = 5, source_filter=None) -> list[dict]:
        return [
            {
                "text": "V-CIP is an alternate method of customer identification with live video.",
                "source": "rbi_kyc_master_direction.pdf",
                "page": 18,
                "similarity_score": 0.78,
            },
            {
                "text": "Regulated entities must capture live geo-tagging and explicit consent in V-CIP.",
                "source": "rbi_kyc_master_direction.pdf",
                "page": 19,
                "similarity_score": 0.71,
            },
        ]

    monkeypatch.setattr(agent_module, "generate_text", fake_llm)
    monkeypatch.setattr(agent_module, "search_policies", fake_search)

    result = agent_module.run_agentic_rag("What is Video KYC V-CIP?")

    assert result["evidence_status"] == "strong"
    assert result["retry_count"] == 0
    assert "rbi_kyc_master_direction.pdf" in result["final_answer"]
    assert len(result["citations"]) == 2
    assert any("Query Planner" in step for step in result["agent_trace"])
    assert any("Evidence Grader" in step for step in result["agent_trace"])
    assert any("Synthesizer" in step for step in result["agent_trace"])


def test_agentic_rag_vague_query_triggers_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    """(b) Vague query ('rules for online loan apps') rewrites after weak attempt and succeeds."""
    planner_calls: list[str] = []
    search_queries: list[str] = []

    def fake_llm(prompt: str, temperature: float = 0.1) -> str:
        if "search planner" in prompt.lower():
            planner_calls.append(prompt)
            if len(planner_calls) == 1:
                return "online loan apps rules"
            return "Digital Lending Directions Lending Service Providers APR Key Fact Statement"
        if "evidence grader" in prompt.lower():
            # First search yields weak/irrelevant chunks; rewritten query yields strong chunks.
            if "Key Fact Statement" in prompt:
                return "1: YES\n2: YES"
            return "1: NO\n2: NO"
        return (
            "Digital lenders must provide a Key Fact Statement (KFS) and disclose APR "
            "[rbi_digital_lending_2025.pdf, Page 7]."
        )

    def fake_search(query: str, top_k: int = 5, source_filter=None) -> list[dict]:
        search_queries.append(query)
        if "Digital Lending Directions" in query:
            return [
                {
                    "text": "REs shall provide a Key Fact Statement (KFS) containing APR details.",
                    "source": "rbi_digital_lending_2025.pdf",
                    "page": 7,
                    "similarity_score": 0.74,
                },
                {
                    "text": "Loan disbursal must occur directly into the borrower's bank account.",
                    "source": "rbi_digital_lending_2025.pdf",
                    "page": 9,
                    "similarity_score": 0.68,
                },
            ]
        return [
            {
                "text": "General index page of RBI circular.",
                "source": "rbi_digital_lending_2025.pdf",
                "page": 1,
                "similarity_score": 0.31,
            },
            {
                "text": "Definitions section overview.",
                "source": "rbi_digital_lending_2025.pdf",
                "page": 2,
                "similarity_score": 0.28,
            },
        ]

    monkeypatch.setattr(agent_module, "generate_text", fake_llm)
    monkeypatch.setattr(agent_module, "search_policies", fake_search)

    result = agent_module.run_agentic_rag("rules for online loan apps")

    assert result["retry_count"] == 1
    assert result["evidence_status"] == "strong"
    assert len(search_queries) == 2
    assert "Digital Lending Directions" in result["rewritten_query"]
    assert "[rbi_digital_lending_2025.pdf, Page 7]" in result["final_answer"]
    assert len(result["citations"]) == 2


def test_agentic_rag_out_of_scope_triggers_insufficient_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(c) Out-of-scope query retries max 2 times and returns Insufficient Evidence."""
    search_queries: list[str] = []

    def fake_llm(prompt: str, temperature: float = 0.1) -> str:
        if "search planner" in prompt.lower():
            return f"mars capital banking policy attempt {len(search_queries)}"
        if "evidence grader" in prompt.lower():
            return "1: NO"
        raise AssertionError("Synthesizer LLM should not be called when evidence is insufficient.")

    def fake_search(query: str, top_k: int = 5, source_filter=None) -> list[dict]:
        search_queries.append(query)
        return [
            {
                "text": "Reserve Bank of India KYC Master Direction.",
                "source": "rbi_kyc_master_direction.pdf",
                "page": 1,
                "similarity_score": 0.12,
            }
        ]

    monkeypatch.setattr(agent_module, "generate_text", fake_llm)
    monkeypatch.setattr(agent_module, "search_policies", fake_search)

    result = agent_module.run_agentic_rag("What is the capital of Mars?")

    assert result["evidence_status"] == "insufficient"
    assert result["retry_count"] == 2
    assert len(search_queries) == 3  # Initial attempt + 2 retries
    assert "Insufficient Evidence" in result["final_answer"]
    assert "What was searched" in result["final_answer"]
    assert result["citations"] == []
