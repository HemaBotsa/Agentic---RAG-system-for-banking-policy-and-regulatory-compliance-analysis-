"""Central configuration for the Agentic RAG Banking Compliance System.

Loads environment variables from `.env` and defines project-wide paths,
model defaults, and RAG hyperparameters in one place so every module
stays clean and easy to maintain.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 1. Project Paths
# ---------------------------------------------------------------------------
# Resolve the repository root regardless of where commands are run from.
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data"
RBI_POLICIES_DIR = DATA_DIR / "policies"
SAMPLE_BANK_POLICIES_DIR = DATA_DIR / "sample_bank_policies"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
EVAL_DIR = BASE_DIR / "eval"

# ---------------------------------------------------------------------------
# 2. Environment Variables & API Keys
# ---------------------------------------------------------------------------
load_dotenv(dotenv_path=BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# ---------------------------------------------------------------------------
# 3. Model & Embedding Configuration
# ---------------------------------------------------------------------------
# Primary LLM (Google Gemini) and optional free-tier fallback (Groq)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Local open-source HuggingFace embedding model (runs offline via sentence-transformers)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# 4. Chunking & Vector Store Defaults
# ---------------------------------------------------------------------------
CHROMA_COLLECTION_NAME = "rbi_policies"
CHUNK_SIZE = 700        # Characters per text chunk
CHUNK_OVERLAP = 120     # Overlap to preserve context across chunk boundaries
TOP_K_RESULTS = 5       # Number of regulatory chunks retrieved per query


def validate_config() -> dict[str, bool]:
    """Check that key project folders exist and API keys are configured."""
    return {
        "rbi_policies_dir_exists": RBI_POLICIES_DIR.exists(),
        "sample_policies_dir_exists": SAMPLE_BANK_POLICIES_DIR.exists(),
        "chroma_db_dir_exists": CHROMA_DB_DIR.exists(),
        "gemini_api_key_set": bool(GEMINI_API_KEY),
        "groq_api_key_set": bool(GROQ_API_KEY),
    }


if __name__ == "__main__":
    print("Project Base Directory:", BASE_DIR)
    print("Configuration Status:")
    for key, ok in validate_config().items():
        status = "OK" if ok else "MISSING"
        print(f"  - {key}: {status}")
