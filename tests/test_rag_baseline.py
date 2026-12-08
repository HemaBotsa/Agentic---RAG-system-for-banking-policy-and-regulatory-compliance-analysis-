"""Unit tests for `backend/src/llm.py` and `backend/src/rag_baseline.py`."""

import pytest

import backend.src.llm as llm_module
import backend.src.rag_baseline as rag_module


def test_generate_text_defaults_to_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generate_text routes to Gemini by default."""
    monkeypatch.setattr(llm_module, "load_dotenv", lambda **kwargs: True)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    captured: dict = {}

    def fake_gemini(prompt: str, temperature: float, api_key: str) -> str:
        captured["prompt"] = prompt
        captured["temperature"] = temperature
        captured["api_key"] = api_key
        return "Gemini response"

    monkeypatch.setattr(llm_module, "_call_gemini", fake_gemini)

    result = llm_module.generate_text("Explain KYC", temperature=0.1)
    assert result == "Gemini response"
    assert captured == {
        "prompt": "Explain KYC",
        "temperature": 0.1,
        "api_key": "test-gemini-key",
    }


def test_generate_text_switches_to_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generate_text switches to Groq when LLM_PROVIDER='groq'."""
    monkeypatch.setattr(llm_module, "load_dotenv", lambda **kwargs: True)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    monkeypatch.setattr(
        llm_module,
        "_call_groq",
        lambda prompt, temperature, api_key: f"Groq:{api_key}:{temperature}",
    )

    result = llm_module.generate_text("Explain APR", temperature=0.2)
    assert result == "Groq:test-groq-key:0.2"


def test_generate_text_missing_key_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing API keys produce clear ValueError messages."""
    monkeypatch.setattr(llm_module, "load_dotenv", lambda **kwargs: True)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        llm_module.generate_text("Hello")


def test_format_evidence_blocks_and_answer_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify evidence block formatting, citation prompt, and return dict structure."""
    fake_chunks = [
        {
            "text": "High-risk customers require KYC updation at least once every two years.",
            "source": "rbi_kyc_master_direction.pdf",
            "page": 45,
            "similarity_score": 0.8721,
        }
    ]
    monkeypatch.setattr(rag_module, "search_policies", lambda **kwargs: fake_chunks)

    captured_prompt: dict = {}

    def fake_generate(prompt: str, temperature: float = 0.1) -> str:
        captured_prompt["prompt"] = prompt
        captured_prompt["temperature"] = temperature
        return "High-risk KYC must be updated every 2 years [rbi_kyc_master_direction.pdf, Page 45]."

    monkeypatch.setattr(rag_module, "generate_text", fake_generate)

    result = rag_module.answer_question("What is high-risk KYC updation frequency?")

    assert result["mode"] == "basic_rag"
    assert "[rbi_kyc_master_direction.pdf, Page 45]" in result["answer"]
    assert captured_prompt["temperature"] == 0.1
    assert "[1] [Source: rbi_kyc_master_direction.pdf, Page: 45]" in captured_prompt["prompt"]
    assert len(result["sources"]) == 1
    assert set(result["sources"][0].keys()) == {"source", "page", "snippet", "score"}


def test_answer_question_empty_retrieval_returns_insufficient_msg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty vector search returns the standard insufficient-evidence message."""
    monkeypatch.setattr(rag_module, "search_policies", lambda **kwargs: [])

    result = rag_module.answer_question("What is the capital of Mars?")
    assert result == {
        "answer": rag_module.INSUFFICIENT_EVIDENCE_MSG,
        "sources": [],
        "mode": "basic_rag",
    }
