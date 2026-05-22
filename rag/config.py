"""
Single source of truth for paths, model names, and tuning parameters.

Every other module reads from here. Changing a value here changes the whole
session consistently — which is why most of these are deliberately hard-coded
rather than configurable (they are part of the teaching).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env once, at import time, so every entry point sees the same environment.
load_dotenv()


# --------------------------------------------------------------------------
# Paths — all derived from the repo root so the repo is location-independent.
# --------------------------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT / "data"

# INDEX_DIR is the one path the environment may override (it is large, gitignored,
# and sometimes useful to place on a faster/larger volume).
INDEX_DIR: Path = Path(os.getenv("RAG_INDEX_DIR", str(ROOT / "indices"))).resolve()

POLICY_PDF: Path = DATA_DIR / "mmt_policy_master.pdf"
FAQ_DIR: Path = DATA_DIR / "faq"
PARTNER_TERMS_DIR: Path = DATA_DIR / "partner_terms"
CHATS_JSON: Path = DATA_DIR / "support_chats.json"
BOOKINGS_CSV: Path = DATA_DIR / "bookings.csv"


# --------------------------------------------------------------------------
# Backend — which Google API the chat/embedding calls go through.
#   'ai_studio' — Generative Language API (AI Studio key). Blueprint default.
#                 Free tier, but tightly rate-limited (~100 embeddings/min).
#   'vertex'    — Vertex AI. Service-account auth, far higher quotas.
# --------------------------------------------------------------------------
RAG_BACKEND: str = os.getenv("RAG_BACKEND", "ai_studio").strip().lower()
GCP_PROJECT: str | None = os.getenv("GCP_PROJECT")
GCP_LOCATION: str = os.getenv("GCP_LOCATION", "us-central1")
USE_VERTEX: bool = RAG_BACKEND == "vertex"


# --------------------------------------------------------------------------
# Models — overridable so the session can be re-pointed without code edits.
# --------------------------------------------------------------------------
GEMINI_CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
GEMINI_EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_LIVE_MODEL: str = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live")


# --------------------------------------------------------------------------
# Embedding parameters — Gemini optimizes document vs query embeddings
# differently, so the task type matters.
# --------------------------------------------------------------------------
EMBED_TASK_DOCUMENT: str = "RETRIEVAL_DOCUMENT"
EMBED_TASK_QUERY: str = "RETRIEVAL_QUERY"
EMBED_DIM: int = 768


# --------------------------------------------------------------------------
# Chunking — deliberately fixed; the failure modes depend on these values.
# --------------------------------------------------------------------------
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200


# --------------------------------------------------------------------------
# Retrieval.
# --------------------------------------------------------------------------
TOP_K: int = 5
# The rebuilt pipelines (B1+) hand a generous candidate set to the LLM and let
# it do the final relevance filtering — rather than pruning hard to TOP_K and
# risking a good chunk being cut. B0 stays at TOP_K (the naive baseline).
GENERATION_K: int = 12
RERANK_INITIAL_K: int = 50
RERANK_FINAL_K: int = 5
CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
HYBRID_WEIGHTS: list[float] = [0.5, 0.5]
RRF_K: int = 60


# --------------------------------------------------------------------------
# Generation.
# --------------------------------------------------------------------------
LLM_TEMPERATURE: float = 0.0
LLM_MAX_OUTPUT_TOKENS: int = 8192


# --------------------------------------------------------------------------
# Source authority ranking — used by the B3+ metadata-filtered retriever and
# the conflict-aware generator to resolve contradictions between sources.
# Higher wins.
# --------------------------------------------------------------------------
AUTHORITY_RANK: dict[str, int] = {
    "master": 3,
    "partner": 2,
    "structured": 2,
    "faq": 1,
    "chat": 0,
}


def validate() -> None:
    """Fail fast with helpful messages if the environment is not ready.

    Called at every entry point (indexer, console, voice) so misconfiguration
    surfaces immediately instead of as a confusing downstream error.
    """
    if USE_VERTEX:
        if not GCP_PROJECT:
            raise RuntimeError(
                "RAG_BACKEND=vertex but GCP_PROJECT is not set. Add GCP_PROJECT "
                "(and optionally GCP_LOCATION) to .env."
            )
        creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        if creds and not Path(creds).is_file():
            raise RuntimeError(
                f"GOOGLE_APPLICATION_CREDENTIALS points to a missing file: {creds}"
            )
        # If GOOGLE_APPLICATION_CREDENTIALS is unset, Vertex falls back to
        # Application Default Credentials (gcloud auth) — that is allowed.
    elif not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.template to .env and add your "
            "Gemini API key from https://aistudio.google.com/apikey"
        )
    if not DATA_DIR.is_dir():
        raise RuntimeError(
            f"Data directory not found at {DATA_DIR}. Unzip mmt_data_pack.zip "
            f"so its contents land directly in {DATA_DIR}."
        )
    missing = [
        p.name
        for p in (POLICY_PDF, CHATS_JSON, BOOKINGS_CSV, FAQ_DIR, PARTNER_TERMS_DIR)
        if not p.exists()
    ]
    if missing:
        raise RuntimeError(
            f"Data pack is incomplete — missing: {', '.join(missing)}. "
            f"Re-unzip mmt_data_pack.zip into {DATA_DIR}."
        )
