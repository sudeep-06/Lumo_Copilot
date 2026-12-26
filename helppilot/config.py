"""Central configuration: agent identity, model IDs, paths, and dynamic tracing.

Values are resolved via helper functions where runtime updates matter (e.g.
Settings tab provider switches) so stale module-import bindings never bite us.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Agent branding -----------------------------------------------------------
AGENT_NAME = "Lumo"
AGENT_TAGLINE = "Intelligent Support Copilot"
AGENT_VERSION = "1.0.0"

# --- Default Groq Model IDs (kept for backward compatibility with eval.py) ----
TRIAGE_MODEL = "openai/gpt-oss-20b"
SOLVER_MODEL = "openai/gpt-oss-120b"
REVIEWER_MODEL = "openai/gpt-oss-120b"

# --- Retrieval / reranking models ---------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- Secrets (read dynamically when needed; attribute kept for compat) --------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def get_groq_api_key() -> str | None:
    return os.getenv("GROQ_API_KEY") or None


# --- Filesystem paths ---------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "helppilot.db"
CHROMA_DIR = DATA_DIR / "chroma"
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.sqlite"

CHROMA_COLLECTION = "helppilot_kb"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def setup_tracing() -> bool:
    """Enable LangSmith tracing if configured and return active status."""
    tracing_on = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    has_key = bool(os.getenv("LANGSMITH_API_KEY"))
    if tracing_on and has_key:
        os.environ.setdefault("LANGSMITH_PROJECT", "helppilot")
        os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
        return True
    return False
