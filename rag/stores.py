"""
Storage backends — Chroma (dense) and BM25 (sparse).

Each chunking strategy gets its own Chroma collection and its own pickled
BM25 index, so a pipeline can switch strategies cleanly. All Chroma
collections share one persist directory, as Chroma intends.
"""

from __future__ import annotations

import pickle
import time
from copy import deepcopy

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from rag import config
from rag.embeddings import document_embeddings, query_embeddings

_CHROMA_DIR = config.INDEX_DIR / "chroma"
_BM25_DIR = config.INDEX_DIR / "bm25"

# Chroma only accepts scalar metadata values; anything else is dropped.
_SCALAR_TYPES = (str, int, float, bool)


def chroma_collection_name(strategy: str) -> str:
    """Return the canonical Chroma collection name for a chunking strategy."""
    return f"mmt_{strategy}"


def _sanitize_for_chroma(docs: list[Document]) -> list[Document]:
    """Copy docs with metadata reduced to scalar values Chroma accepts.

    ``None`` and complex values are dropped — callers read metadata with
    ``.get()``, so a missing key behaves identically to a ``None`` value.
    """
    clean: list[Document] = []
    for doc in docs:
        metadata = {
            k: v for k, v in doc.metadata.items() if isinstance(v, _SCALAR_TYPES)
        }
        clean.append(Document(page_content=doc.page_content, metadata=metadata))
    return clean


# Embedding requests are bounded two ways: instance count (Vertex allows < 251)
# and total tokens (text-embedding-005 caps at 20k). Batches respect both.
# Larger batches mean fewer requests — easier on per-minute rate quotas.
_EMBED_BATCH = 200
_EMBED_TOKEN_CAP = 15000  # est. tokens/request — safe margin under the 20k limit
# A short pause between batches smooths out per-minute rate quotas.
_BATCH_PAUSE_S = 3.0
# On a 429, wait a full minute (per-minute quotas refill) and retry the batch.
_QUOTA_WAIT_S = 60.0
_MAX_QUOTA_RETRIES = 8


def _token_batches(docs: list[Document]):
    """Yield doc batches bounded by both instance count and estimated tokens.

    Token count is estimated conservatively at ~3 chars/token so real requests
    stay comfortably under the embedding model's per-request token limit.
    """
    batch: list[Document] = []
    batch_tokens = 0
    for doc in docs:
        est = len(doc.page_content) // 3 + 1
        if batch and (len(batch) >= _EMBED_BATCH or batch_tokens + est > _EMBED_TOKEN_CAP):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(doc)
        batch_tokens += est
    if batch:
        yield batch


def build_chroma(docs: list[Document], strategy: str) -> Chroma:
    """Embed ``docs`` and persist them to a named Chroma collection.

    Idempotent — any prior collection for this strategy is dropped first.
    Documents are added in batches so each embedding request stays within the
    backend's per-request instance limit.
    """
    _CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    name = chroma_collection_name(strategy)
    clean = _sanitize_for_chroma(docs)

    store = Chroma(
        collection_name=name,
        embedding_function=document_embeddings(),
        persist_directory=str(_CHROMA_DIR),
    )
    store.delete_collection()  # clear any prior build for a clean rebuild
    store = Chroma(
        collection_name=name,
        embedding_function=document_embeddings(),
        persist_directory=str(_CHROMA_DIR),
    )

    batches = list(_token_batches(clean))
    for i, batch in enumerate(batches):
        _add_with_retry(store, batch)
        if i + 1 < len(batches):
            time.sleep(_BATCH_PAUSE_S)
    return store


def _add_with_retry(store: Chroma, batch: list[Document]) -> None:
    """Add one batch to Chroma, retrying through embedding rate-quota (429) errors.

    A 429 means the per-minute embedding quota is spent; waiting a minute lets
    it refill. This lets the build self-pace to whatever the project allows.
    """
    for attempt in range(1, _MAX_QUOTA_RETRIES + 1):
        try:
            store.add_documents(batch)
            return
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            is_quota = "429" in message or "RESOURCE_EXHAUSTED" in message
            if not is_quota or attempt == _MAX_QUOTA_RETRIES:
                raise
            time.sleep(_QUOTA_WAIT_S)


def load_chroma(strategy: str) -> Chroma:
    """Open an existing Chroma collection, ready for ``.as_retriever()``.

    The query-typed embedding function is attached here so user queries are
    embedded with ``RETRIEVAL_QUERY`` while stored chunks used
    ``RETRIEVAL_DOCUMENT`` at build time.
    """
    return Chroma(
        collection_name=chroma_collection_name(strategy),
        embedding_function=query_embeddings(),
        persist_directory=str(_CHROMA_DIR),
    )


def _bm25_path(strategy: str):
    """Return the pickle path for a strategy's BM25 index."""
    return _BM25_DIR / f"{strategy}.pkl"


def build_bm25(docs: list[Document], strategy: str) -> BM25Retriever:
    """Build a BM25 retriever over ``docs`` and pickle it to disk."""
    _BM25_DIR.mkdir(parents=True, exist_ok=True)
    retriever = BM25Retriever.from_documents(deepcopy(docs))
    with _bm25_path(strategy).open("wb") as fh:
        pickle.dump(retriever, fh)
    return retriever


def load_bm25(strategy: str) -> BM25Retriever:
    """Load the pickled BM25 retriever for a chunking strategy."""
    path = _bm25_path(strategy)
    if not path.exists():
        raise FileNotFoundError(
            f"No BM25 index for strategy {strategy!r} at {path}. "
            f"Run: uv run python -m indexer.build_indices"
        )
    with path.open("rb") as fh:
        return pickle.load(fh)
