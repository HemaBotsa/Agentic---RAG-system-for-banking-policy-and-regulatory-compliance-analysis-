# Agentic RAG System for Banking Policy and Regulatory Compliance Analysis

**Academic Mini Project (BCS586)** — A modular, beginner-friendly Agentic Retrieval-Augmented Generation (RAG) system that checks internal bank policies against official Reserve Bank of India (RBI) regulations, identifies compliance gaps, and generates cited reports.

---

## Project Architecture & 4 BCS586 Modules

### Module 1: Policy Ingestion & Vector Indexing (`backend/src/ingest.py`, `backend/src/vectorstore.py`)
- Extracts text and 1-indexed page metadata from official RBI PDFs in `data/policies/` using **PyMuPDF (`pymupdf`)**.
- Splits regulatory text into overlapping chunks (`chunk_size=700`, `chunk_overlap=120`) using **`langchain-text-splitters`**.
- Generates local embeddings with **`sentence-transformers`** (`all-MiniLM-L6-v2`) and persists them into **`chromadb`** (`chroma_db/`).

### Module 2: Regulatory Context Retrieval (`backend/src/vectorstore.py`, `backend/src/rag_baseline.py`)
- Converts internal policy clauses or user compliance questions into vector embeddings.
- Queries ChromaDB using cosine similarity to retrieve top-$k$ RBI clauses with exact document name and page citations.

### Module 3: Agentic Compliance Analysis Workflow (`backend/src/agent_graph.py`, `backend/src/compliance_tools.py`)
- Orchestrates a 3-agent Corrective RAG (CRAG) workflow using **`langgraph`** and **`langchain-core`**.
- Calls **`google-genai`** (Gemini API) or **`groq`** (optional fallback via `backend/src/llm.py`) to:
  1. Expand informal banking questions into RBI terminology and rewrite weak queries (max 2 retries).
  2. Grade retrieved chunks (`YES`/`NO`) for relevance before answering.
  3. Synthesize citation-grounded answers or trigger an `Insufficient Evidence` guardrail.
  4. Audit internal bank policies clause-by-clause (`check_policy_compliance`) and compare RBI policies (`compare_policies`).

### Module 4: Interactive Dashboard, Export & Evaluation (`frontend/app.py`, `tests/`, `eval/`)
- Provides a clean 4-tab **`streamlit`** RegTech dashboard in `frontend/app.py` (*Regulatory Q&A*, *Policy Compliance Checker*, *Policy Comparison*, *Evaluation Dashboard*).
- Exports formatted audit reports to Markdown and PDF using **`fpdf2`**.
- Validates components with **`pytest`** (`tests/`) and supports evaluation in `eval/`.

---

## Folder Structure

```text
.
├── frontend/
│   ├── __init__.py
│   └── app.py                    # Streamlit RegTech web UI
├── backend/
│   ├── __init__.py
│   └── src/                      # Core RAG, LLM, LangGraph & compliance modules
│       ├── __init__.py
│       ├── config.py             # Centralized paths, model names, and settings
│       ├── ingest.py             # PyMuPDF PDF extraction & cleaning
│       ├── vectorstore.py        # Chunking, embeddings & ChromaDB storage
│       ├── llm.py                # Gemini / Groq LLM wrapper
│       ├── rag_baseline.py       # Basic RAG baseline
│       ├── agent_graph.py        # LangGraph 3-agent CRAG workflow
│       └── compliance_tools.py   # Gap audit, comparison & Markdown/PDF export
├── data/
│   ├── policies/                 # Official RBI regulatory PDFs (ground truth)
│   └── sample_bank_policies/     # Sample internal bank policies for testing
├── chroma_db/                    # Local persistent ChromaDB store (git-ignored)
├── tests/                        # Pytest unit and UI smoke tests
├── eval/                         # Evaluation scripts and benchmark questions
├── .env.example                  # Template for API keys
├── .gitignore                    # Git ignore rules (.env, venv/, chroma_db/, caches)
├── requirements.txt              # Free, open-source Python dependencies
└── README.md                     # Project overview and setup guide
```

---

## Why `chroma_db/` Is Excluded from GitHub

`chroma_db/` stores binary SQLite and HNSW vector index files generated from `data/policies/`. It is excluded in `.gitignore` so large binary database files are not committed to Git history. After cloning the repository, regenerate the vector database locally with one command (see Step 4 below).

---

## Setup & Launch Instructions (Windows / PowerShell)

1. **Create and activate a Python virtual environment** (Python 3.12 recommended):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   - Copy `.env.example` to `.env`:
     ```powershell
     Copy-Item .env.example .env
     ```
   - Add your `GEMINI_API_KEY` (and optional `GROQ_API_KEY`) inside `.env`.

4. **Verify config & build the ChromaDB index from `data/policies/`:**
   ```powershell
   python -m backend.src.config
   python -m backend.src.vectorstore
   ```

5. **Launch the Streamlit frontend:**
   ```powershell
   streamlit run frontend/app.py
   ```

6. **Run the test suite:**
   ```powershell
   pytest -v
   ```
