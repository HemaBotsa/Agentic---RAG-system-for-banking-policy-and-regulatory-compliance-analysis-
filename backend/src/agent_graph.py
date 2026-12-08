"""Module 3: Corrective RAG (CRAG) Agentic Workflow using LangGraph.

Implements a 3-agent + 1-retriever state machine:
  1. query_planner_node   - Expands informal banking questions into RBI terminology
                            and rewrites weak queries on retry.
  2. retrieve_node        - Fetches top-k chunks from ChromaDB (`search_policies`).
  3. evidence_grader_node - Grades retrieved chunks (YES/NO) and decides whether
                            evidence is strong, needs a rewrite loop, or is insufficient.
  4. synthesizer_node     - Produces a citation-grounded compliance answer or a
                            transparent Insufficient Evidence refusal.
"""

import argparse
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from backend.src.config import TOP_K_RESULTS
from backend.src.llm import generate_text
from backend.src.vectorstore import search_policies


class AgentState(TypedDict):
    """Shared state passed between all nodes in the CRAG LangGraph workflow."""

    original_query: str
    rewritten_query: str
    intent: str  # "qa", "compliance_check", or "comparison"
    source_filter: str | None
    retrieved_chunks: list[dict]
    relevant_chunks: list[dict]
    evidence_status: str  # "strong", "weak", or "insufficient"
    retry_count: int
    final_answer: str
    citations: list[dict]
    agent_trace: list[str]


def _detect_intent(query: str) -> str:
    """Classify the user's banking query into qa, compliance_check, or comparison."""
    lower = query.lower()
    if any(word in lower for word in ("compare", "difference", "versus", "vs ")):
        return "comparison"
    if any(
        word in lower
        for word in ("comply", "compliance", "gap", "violation", "audit", "check policy")
    ):
        return "compliance_check"
    return "qa"


def query_planner_node(state: AgentState) -> dict:
    """Agent 1: Expand banking queries into RBI terminology or rewrite on retry."""
    original_query = state["original_query"]
    retry_count = state.get("retry_count", 0)
    previous_query = state.get("rewritten_query", "")
    intent = state.get("intent") or _detect_intent(original_query)
    trace = list(state.get("agent_trace", []))

    if retry_count == 0:
        prompt = (
            "You are an RBI banking regulatory search planner.\n"
            "Rewrite the user's banking question into concise formal Reserve Bank of India (RBI) "
            "regulatory search keywords so a vector database finds the exact Master Direction.\n"
            "Examples:\n"
            '- "video KYC" -> "V-CIP Video based Customer Identification Process KYC Master Direction"\n'
            '- "rules for online loan apps" -> "Digital Lending Directions Lending Service Providers LSP DLA APR Key Fact Statement"\n'
            "Return ONLY the rewritten search query string, with no quotes or explanation.\n\n"
            f"User Question: {original_query}\n"
            "Search Query:"
        )
    else:
        prompt = (
            "You are an RBI banking regulatory search planner.\n"
            "The previous search query returned weak or irrelevant regulatory chunks.\n"
            "Generate an alternative search query using different RBI regulatory synonyms "
            "and official Master Direction terminology.\n"
            "Return ONLY the new search query string, with no quotes or explanation.\n\n"
            f"Original Question: {original_query}\n"
            f"Previous Weak Query (attempt {retry_count}): {previous_query}\n"
            "Alternative Search Query:"
        )

    try:
        rewritten = generate_text(prompt, temperature=0.1).strip().strip('"').strip("'")
        if not rewritten:
            rewritten = original_query
        planner_note = ""
    except Exception as exc:
        rewritten = original_query
        planner_note = f" (LLM fallback to raw query: {exc})"

    action = "Initial expansion" if retry_count == 0 else f"Retry {retry_count} rewrite"
    trace.append(
        f"[Agent 1 - Query Planner] {action} | Intent: {intent} | Query: '{rewritten}'{planner_note}"
    )

    return {
        "rewritten_query": rewritten,
        "intent": intent,
        "agent_trace": trace,
    }


def retrieve_node(state: AgentState) -> dict:
    """Retriever Node: Fetch top-k matching chunks from ChromaDB."""
    query = state["rewritten_query"] or state["original_query"]
    source_filter = state.get("source_filter")
    trace = list(state.get("agent_trace", []))

    chunks = search_policies(
        query=query,
        top_k=TOP_K_RESULTS,
        source_filter=source_filter,
    )

    trace.append(
        f"[Retriever] Retrieved {len(chunks)} chunk(s) for '{query}'"
        + (f" (filter={source_filter})" if source_filter else "")
        + "."
    )

    return {
        "retrieved_chunks": chunks,
        "agent_trace": trace,
    }


def _parse_yes_no_grades(llm_output: str, count: int) -> list[bool]:
    """Parse numbered YES/NO lines from the grader LLM output."""
    decisions = [False] * count
    for line in llm_output.splitlines():
        match = re.match(r"^\s*\[?(\d+)\]?\s*[:.\-)]?\s*(YES|NO)\b", line, re.IGNORECASE)
        if match:
            idx = int(match.group(1)) - 1
            if 0 <= idx < count:
                decisions[idx] = match.group(2).upper() == "YES"
    return decisions


def evidence_grader_node(state: AgentState) -> dict:
    """Agent 2: Grade retrieved chunks for relevance and route strong/weak/insufficient."""
    original_query = state["original_query"]
    retrieved = state.get("retrieved_chunks", [])
    retry_count = state.get("retry_count", 0)
    trace = list(state.get("agent_trace", []))

    if not retrieved:
        relevant_chunks: list[dict] = []
    else:
        numbered_chunks = "\n\n".join(
            f"[{idx}] Source: {c['source']} (Page {c['page']})\n{c['text']}"
            for idx, c in enumerate(retrieved, start=1)
        )
        prompt = (
            "You are a strict RBI regulatory evidence grader.\n"
            "For each numbered chunk below, decide whether it directly helps answer "
            "the User Question with relevant RBI policy facts.\n"
            "Respond with ONLY one line per chunk in the exact format:\n"
            "1: YES\n"
            "2: NO\n\n"
            f"User Question: {original_query}\n\n"
            f"Chunks:\n{numbered_chunks}\n\n"
            "Grades:"
        )
        try:
            grade_output = generate_text(prompt, temperature=0.0)
            keep_flags = _parse_yes_no_grades(grade_output, len(retrieved))
            relevant_chunks = [c for c, keep in zip(retrieved, keep_flags) if keep]
        except Exception:
            relevant_chunks = []

    has_high_confidence = any(
        float(c.get("similarity_score", 0.0)) >= 0.55 for c in relevant_chunks
    )

    if len(relevant_chunks) >= 2 or (len(relevant_chunks) >= 1 and has_high_confidence):
        evidence_status = "strong"
        next_retry = retry_count
        decision_note = "Strong evidence found -> proceeding to synthesizer."
    elif retry_count < 2:
        evidence_status = "weak"
        next_retry = retry_count + 1
        decision_note = (
            f"Weak evidence ({len(relevant_chunks)} relevant chunk(s)) -> "
            f"retrying query rewrite ({next_retry}/2)."
        )
    else:
        evidence_status = "insufficient"
        next_retry = retry_count
        decision_note = (
            "Insufficient evidence after max 2 retries -> triggering guardrail."
        )

    trace.append(
        f"[Agent 2 - Evidence Grader] Kept {len(relevant_chunks)}/{len(retrieved)} chunk(s). "
        f"Status='{evidence_status}'. {decision_note}"
    )

    return {
        "relevant_chunks": relevant_chunks,
        "evidence_status": evidence_status,
        "retry_count": next_retry,
        "agent_trace": trace,
    }


def _deduplicate_citations(chunks: list[dict]) -> list[dict]:
    """Deduplicate citations by (source, page) while keeping highest score."""
    seen: dict[tuple[str, int], dict] = {}
    for chunk in chunks:
        key = (chunk["source"], int(chunk["page"]))
        score = float(chunk.get("similarity_score", 0.0))
        if key not in seen or score > seen[key]["score"]:
            seen[key] = {
                "source": chunk["source"],
                "page": int(chunk["page"]),
                "snippet": chunk["text"][:220],
                "score": score,
            }
    return list(seen.values())


def synthesizer_node(state: AgentState) -> dict:
    """Agent 3: Synthesize a cited compliance answer or return Insufficient Evidence."""
    original_query = state["original_query"]
    evidence_status = state["evidence_status"]
    relevant_chunks = state.get("relevant_chunks", [])
    trace = list(state.get("agent_trace", []))

    if evidence_status == "insufficient" or not relevant_chunks:
        searched_queries = [
            entry for entry in trace if entry.startswith("[Agent 1 - Query Planner]")
        ]
        searched_summary = "\n".join(f"- {item}" for item in searched_queries) or (
            f"- '{state.get('rewritten_query') or original_query}'"
        )
        final_answer = (
            "Insufficient Evidence: Unable to answer this question from the uploaded "
            "RBI banking policy documents.\n\n"
            "What was searched:\n"
            f"{searched_summary}\n\n"
            "Why no answer was generated:\n"
            "After query planning and up to 2 retrieval retries, the evidence grader "
            "did not find sufficient relevant regulatory clauses to support a grounded "
            "response, so no facts were fabricated."
        )
        trace.append(
            "[Agent 3 - Synthesizer] Returned Insufficient Evidence guardrail response."
        )
        return {
            "final_answer": final_answer,
            "citations": [],
            "agent_trace": trace,
        }

    evidence_blocks = "\n\n".join(
        f"[{idx}] [Source: {c['source']}, Page: {c['page']}]\n{c['text']}"
        for idx, c in enumerate(relevant_chunks, start=1)
    )
    prompt = (
        "You are an RBI banking policy and compliance analyst.\n"
        f"Query Intent: {state.get('intent', 'qa')}\n"
        "Instructions:\n"
        "1. Synthesize a concise, well-structured compliance answer grounded ONLY in the "
        "relevant evidence blocks below.\n"
        "2. Cite every factual claim inline using exact format [Document, Page X], "
        "for example [rbi_kyc_master_direction.pdf, Page 45].\n"
        "3. Do not add external knowledge or unverified claims.\n\n"
        f"User Question: {original_query}\n\n"
        f"Relevant Evidence:\n{evidence_blocks}\n\n"
        "Structured Compliance Answer:"
    )

    try:
        final_answer = generate_text(prompt, temperature=0.1)
    except Exception as exc:
        final_answer = f"Error generating compliance synthesis: {exc}"

    citations = _deduplicate_citations(relevant_chunks)
    trace.append(
        f"[Agent 3 - Synthesizer] Generated cited response with {len(citations)} unique citation(s)."
    )

    return {
        "final_answer": final_answer,
        "citations": citations,
        "agent_trace": trace,
    }


def _route_after_grading(state: AgentState) -> str:
    """Conditional edge: retry query planner if evidence is weak, else synthesize."""
    if state["evidence_status"] == "weak":
        return "query_planner"
    return "synthesizer"


def build_agent_graph():
    """Compile and return the LangGraph Corrective RAG workflow."""
    graph = StateGraph(AgentState)
    graph.add_node("query_planner", query_planner_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("evidence_grader", evidence_grader_node)
    graph.add_node("synthesizer", synthesizer_node)

    graph.add_edge(START, "query_planner")
    graph.add_edge("query_planner", "retrieve")
    graph.add_edge("retrieve", "evidence_grader")
    graph.add_conditional_edges(
        "evidence_grader",
        _route_after_grading,
        {
            "query_planner": "query_planner",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_edge("synthesizer", END)
    return graph.compile()


_COMPILED_GRAPH = build_agent_graph()


def run_agentic_rag(query: str, source_filter: str | None = None) -> dict:
    """Execute the 3-agent Corrective RAG workflow for a banking policy query."""
    initial_state: AgentState = {
        "original_query": query,
        "rewritten_query": "",
        "intent": "",
        "source_filter": source_filter,
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "evidence_status": "weak",
        "retry_count": 0,
        "final_answer": "",
        "citations": [],
        "agent_trace": [],
    }
    return _COMPILED_GRAPH.invoke(initial_state)


def main() -> None:
    """CLI demo running sample queries through the Agentic CRAG pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the LangGraph Corrective RAG workflow on a banking query."
    )
    parser.add_argument(
        "--query",
        default="What are the rules for online loan apps?",
        help="Banking policy question to analyze.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional PDF filename filter (e.g., rbi_kyc_master_direction.pdf).",
    )
    args = parser.parse_args()

    result = run_agentic_rag(args.query, source_filter=args.source)
    print(f"Intent: {result['intent']}")
    print(f"Evidence Status: {result['evidence_status']} (retries={result['retry_count']})")
    print("\n--- Agent Trace ---")
    for step in result["agent_trace"]:
        print(" ", step)
    print("\n--- Final Answer ---")
    print(result["final_answer"])
    print("\n--- Citations ---")
    for cit in result["citations"]:
        print(f"  - [{cit['source']}, Page {cit['page']}] (score={cit['score']:.4f})")


if __name__ == "__main__":
    main()
