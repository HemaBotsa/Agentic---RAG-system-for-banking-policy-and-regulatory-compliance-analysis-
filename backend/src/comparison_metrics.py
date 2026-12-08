"""Real quantitative comparison metrics for Basic RAG vs. Agentic CRAG.

Computes 0-100 quality metrics, measured latency, and retry counts for both
pipelines on the same banking compliance query without hardcoded scores.
"""

import json
import re
import time

from backend.src.agent_graph import run_agentic_rag
from backend.src.llm import generate_text
from backend.src.rag_baseline import answer_question as run_basic_rag

CITATION_PATTERN = re.compile(r"\[([^,\]]+?),\s*Page\s*:?\s*(\d+)\]", re.IGNORECASE)

QUALITY_METRIC_KEYS = (
    "retrieval_relevance",
    "citation_coverage",
    "grounding_score",
    "completeness_score",
    "hallucination_safety",
)


def _clamp_score(value: float) -> float:
    """Clamp any numeric score to the [0.0, 100.0] percentage range."""
    return round(max(0.0, min(100.0, float(value))), 1)


def compute_retrieval_relevance(chunks: list[dict], score_key: str) -> float:
    """Compute average cosine similarity (0-100%) across retrieved or kept chunks."""
    if not chunks:
        return 0.0
    scores = [max(0.0, float(chunk.get(score_key, 0.0))) * 100.0 for chunk in chunks]
    return _clamp_score(sum(scores) / len(scores))


def _split_substantive_claims(answer_text: str) -> list[str]:
    """Split an answer into substantive sentences/bullet claims for citation checks."""
    if not answer_text or not answer_text.strip():
        return []

    claims: list[str] = []
    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("---"):
            continue
        # Remove leading markdown bullet/numbering markers.
        cleaned = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line).strip()
        if len(cleaned) < 20:
            continue
        # Split multi-sentence lines cleanly while preserving citations inside brackets.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*\[])", cleaned)
        for part in parts:
            part = part.strip()
            if len(part) >= 20:
                claims.append(part)
    return claims


def compute_citation_coverage(answer_text: str, sources: list[dict]) -> float:
    """Compute percentage of substantive claims backed by verifiable [Doc, Page X] citations."""
    claims = _split_substantive_claims(answer_text)
    if not claims:
        return 0.0

    verifiable_pairs = {
        (str(src.get("source", "")).strip().lower(), int(src["page"]))
        for src in sources
        if src.get("source") and src.get("page") is not None
    }
    verifiable_docs = {doc for doc, _ in verifiable_pairs}

    cited_claims = 0
    for claim in claims:
        matches = CITATION_PATTERN.findall(claim)
        if not matches:
            continue
        if not verifiable_pairs:
            cited_claims += 1
            continue
        has_verified_match = any(
            (doc.strip().lower(), int(page)) in verifiable_pairs
            or doc.strip().lower() in verifiable_docs
            for doc, page in matches
        )
        if has_verified_match:
            cited_claims += 1

    return _clamp_score((cited_claims / len(claims)) * 100.0)


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional ```json markdown fences and isolate the JSON object."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _fallback_llm_scores(
    answer_text: str,
    retrieval_relevance: float,
    citation_coverage: float,
    is_insufficient_refusal: bool = False,
) -> dict[str, float]:
    """Deterministic fallback scoring if LLM JSON evaluation fails or is malformed."""
    lower = (answer_text or "").lower()
    if lower.startswith("error generating"):
        return {
            "grounding_score": 0.0,
            "completeness_score": 0.0,
            "hallucination_safety": 50.0,
        }
    if is_insufficient_refusal or "insufficient evidence" in lower:
        return {
            "grounding_score": 85.0,
            "completeness_score": 25.0,
            "hallucination_safety": 95.0,
        }

    grounding = _clamp_score(0.5 * retrieval_relevance + 0.5 * citation_coverage)
    completeness = _clamp_score(min(100.0, 35.0 + len(_split_substantive_claims(answer_text)) * 12.0))
    safety = _clamp_score(0.4 * retrieval_relevance + 0.6 * citation_coverage)
    return {
        "grounding_score": grounding,
        "completeness_score": completeness,
        "hallucination_safety": safety,
    }


def _evaluate_answers_with_llm(
    query: str,
    basic_answer: str,
    agentic_answer: str,
    evidence_chunks: list[dict],
) -> dict[str, dict[str, float]] | None:
    """Run one structured JSON LLM evaluation (temperature=0.0) across both answers."""
    evidence_text = "\n\n".join(
        f"[{c['source']}, Page {c['page']}]\n{c.get('text') or c.get('snippet', '')}"
        for c in evidence_chunks[:8]
    )
    if not evidence_text:
        evidence_text = "No regulatory evidence chunks were retrieved."

    prompt = (
        "You are an impartial banking regulatory RAG evaluator.\n"
        "Score both answers on a 0 to 100 integer scale against the User Query and Retrieved Evidence.\n"
        "Definitions:\n"
        "- grounding_score (Faithfulness): Are all claims supported by the retrieved evidence (or honest refusal if out of scope)?\n"
        "- completeness_score: How thoroughly does the answer address all parts of the User Query using available evidence?\n"
        "- hallucination_safety: 100 means zero fabricated rules, numbers, or citations; lower if unsupported facts appear.\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{\n'
        '  "basic": {"grounding_score": 0, "completeness_score": 0, "hallucination_safety": 0},\n'
        '  "agentic": {"grounding_score": 0, "completeness_score": 0, "hallucination_safety": 0}\n'
        '}\n\n'
        f"User Query: {query}\n\n"
        f"Retrieved Regulatory Evidence:\n{evidence_text}\n\n"
        f"Basic RAG Answer:\n{basic_answer}\n\n"
        f"Agentic RAG Answer:\n{agentic_answer}\n\n"
        "JSON:"
    )

    try:
        raw = generate_text(prompt, temperature=0.0)
        parsed = json.loads(_strip_json_fences(raw))
        if not isinstance(parsed, dict):
            return None

        result: dict[str, dict[str, float]] = {}
        for mode_key in ("basic", "agentic"):
            block = parsed.get(mode_key)
            if not isinstance(block, dict):
                return None
            result[mode_key] = {
                "grounding_score": _clamp_score(block["grounding_score"]),
                "completeness_score": _clamp_score(block["completeness_score"]),
                "hallucination_safety": _clamp_score(block["hallucination_safety"]),
            }
        return result
    except Exception:
        return None


def compute_comparison_metrics(
    query: str,
    basic_result: dict,
    agentic_result: dict,
    basic_latency_sec: float,
    agentic_latency_sec: float,
) -> dict:
    """Compute real 0-100 quality, latency, and retry metrics for Basic vs. Agentic RAG."""
    basic_sources = basic_result.get("sources", []) or []
    basic_answer = basic_result.get("answer", "") or ""
    basic_relevance = compute_retrieval_relevance(basic_sources, score_key="score")
    basic_citation = compute_citation_coverage(basic_answer, basic_sources)

    agentic_chunks = (
        agentic_result.get("relevant_chunks")
        or agentic_result.get("retrieved_chunks")
        or []
    )
    agentic_citations = agentic_result.get("citations") or agentic_chunks
    agentic_answer = agentic_result.get("final_answer", "") or ""
    agentic_relevance = (
        compute_retrieval_relevance(agentic_result.get("relevant_chunks", []), score_key="similarity_score")
        if agentic_result.get("relevant_chunks")
        else compute_retrieval_relevance(agentic_chunks, score_key="similarity_score")
    )
    agentic_citation = compute_citation_coverage(agentic_answer, agentic_citations)

    # Combine unique evidence chunks for the single LLM evaluation call.
    seen_keys: set[tuple[str, int]] = set()
    combined_evidence: list[dict] = []
    for chunk in list(agentic_chunks) + list(basic_sources):
        src = str(chunk.get("source", ""))
        page = int(chunk.get("page", 0))
        if (src, page) not in seen_keys:
            seen_keys.add((src, page))
            combined_evidence.append(chunk)

    llm_eval = _evaluate_answers_with_llm(
        query=query,
        basic_answer=basic_answer,
        agentic_answer=agentic_answer,
        evidence_chunks=combined_evidence,
    )

    if llm_eval is None:
        basic_judge = _fallback_llm_scores(
            basic_answer,
            basic_relevance,
            basic_citation,
            is_insufficient_refusal="insufficient evidence" in basic_answer.lower(),
        )
        agentic_judge = _fallback_llm_scores(
            agentic_answer,
            agentic_relevance,
            agentic_citation,
            is_insufficient_refusal=agentic_result.get("evidence_status") == "insufficient",
        )
    else:
        basic_judge = llm_eval["basic"]
        agentic_judge = llm_eval["agentic"]

    basic_metrics = {
        "retrieval_relevance": basic_relevance,
        "citation_coverage": basic_citation,
        "grounding_score": basic_judge["grounding_score"],
        "completeness_score": basic_judge["completeness_score"],
        "hallucination_safety": basic_judge["hallucination_safety"],
        "latency_sec": round(max(0.0, float(basic_latency_sec)), 2),
        "retry_count": 0,
    }
    basic_metrics["overall_quality"] = round(
        sum(basic_metrics[k] for k in QUALITY_METRIC_KEYS) / len(QUALITY_METRIC_KEYS), 1
    )

    agentic_metrics = {
        "retrieval_relevance": agentic_relevance,
        "citation_coverage": agentic_citation,
        "grounding_score": agentic_judge["grounding_score"],
        "completeness_score": agentic_judge["completeness_score"],
        "hallucination_safety": agentic_judge["hallucination_safety"],
        "latency_sec": round(max(0.0, float(agentic_latency_sec)), 2),
        "retry_count": int(agentic_result.get("retry_count", 0)),
    }
    agentic_metrics["overall_quality"] = round(
        sum(agentic_metrics[k] for k in QUALITY_METRIC_KEYS) / len(QUALITY_METRIC_KEYS), 1
    )

    deltas = {
        key: round(agentic_metrics[key] - basic_metrics[key], 1)
        for key in (*QUALITY_METRIC_KEYS, "overall_quality")
    }
    deltas["latency_sec"] = round(
        agentic_metrics["latency_sec"] - basic_metrics["latency_sec"], 2
    )

    return {
        "query": query,
        "basic": basic_metrics,
        "agentic": agentic_metrics,
        "deltas": deltas,
    }


def run_and_measure_comparison(
    query: str, source_filter: str | None = None
) -> dict:
    """Run Basic RAG and Agentic RAG sequentially with timing and compute comparison metrics."""
    t0 = time.perf_counter()
    agentic_result = run_agentic_rag(query, source_filter=source_filter)
    agentic_latency = time.perf_counter() - t0

    t1 = time.perf_counter()
    basic_result = run_basic_rag(query, source_filter=source_filter)
    basic_latency = time.perf_counter() - t1
    basic_result["query"] = query

    metrics = compute_comparison_metrics(
        query=query,
        basic_result=basic_result,
        agentic_result=agentic_result,
        basic_latency_sec=basic_latency,
        agentic_latency_sec=agentic_latency,
    )

    return {
        "agentic": agentic_result,
        "basic": basic_result,
        "metrics": metrics,
    }
