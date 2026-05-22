"""
Retrieval strategies, behind a uniform interface.

Each retriever factory returns a callable ``(query) -> RetrievalResult``. The
result carries chunks, scores, the retriever name and latency — the trace
fields the console UI renders.

  - dense  ............ B0, B1, B2
  - sparse ............ component of hybrid
  - hybrid (RRF) ...... B3, B4, B5
  - metadata-filtered . B3, B4, B5  (Q2 fix)
  - reranked .......... B4, B5      (Q4 fix)
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from rag import config
from rag.metrics import chunk_id
from rag.stores import load_bm25, load_chroma

Retriever = Callable[[str], "RetrievalResult"]


def _chunk_key(doc: Document) -> str:
    """True per-chunk identity — a hash of the chunk's content.

    Distinct from ``metrics.chunk_id``, which is *section*-level (many chunks
    share one section id). RRF and the pipeline merge must dedup by actual
    chunk identity — keying on the section id would collapse every chunk of a
    long section into one entry and sum their scores, inflating long sections.
    """
    return hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()


@dataclass
class ScoredChunk:
    """One retrieved chunk with its score and provenance."""

    document: Document
    score: float
    retriever: str  # 'dense' | 'sparse' | 'hybrid' | 'reranked'
    rank: int       # 1-indexed rank within this retriever's output


@dataclass
class RetrievalResult:
    """The full output of a retriever for one query."""

    query: str
    chunks: list[ScoredChunk]
    latency_ms: float
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Cross-encoder — loaded ONCE at module level (the script's B8 narration
# depends on this: local model, no API calls, first download ~80MB to
# ~/.cache/huggingface/, pre-warmed by indexer.build_indices).
# --------------------------------------------------------------------------
_cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL)


def cross_encoder_rerank(
    query: str, chunks: list[Document], top_k: int = config.RERANK_FINAL_K
) -> list[Document]:
    """Score each (query, chunk) pair jointly and return the top_k documents."""
    if not chunks:
        return []
    pairs = [(query, c.page_content) for c in chunks]
    scores = _cross_encoder.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda pair: -pair[0])
    return [doc for _, doc in ranked[:top_k]]


# --------------------------------------------------------------------------
# Dense retrieval (Chroma).
# --------------------------------------------------------------------------
def dense_retriever(strategy: str, k: int = config.TOP_K) -> Retriever:
    """Build a dense retriever over a strategy's Chroma collection."""
    store = load_chroma(strategy)

    def retrieve(query: str) -> RetrievalResult:
        started = time.perf_counter()
        hits = store.similarity_search_with_relevance_scores(query, k=k)
        latency = (time.perf_counter() - started) * 1000
        chunks = [
            ScoredChunk(document=doc, score=float(score), retriever="dense", rank=i)
            for i, (doc, score) in enumerate(hits, start=1)
        ]
        return RetrievalResult(query=query, chunks=chunks, latency_ms=latency)

    return retrieve


# --------------------------------------------------------------------------
# Sparse retrieval (BM25).
# --------------------------------------------------------------------------
def sparse_retriever(strategy: str, k: int = config.TOP_K) -> Retriever:
    """Build a sparse BM25 retriever over a strategy's pickled index."""
    bm25 = load_bm25(strategy)

    def retrieve(query: str) -> RetrievalResult:
        started = time.perf_counter()
        tokens = bm25.preprocess_func(query)
        scores = bm25.vectorizer.get_scores(tokens)
        ranked = sorted(zip(bm25.docs, scores), key=lambda p: p[1], reverse=True)[:k]
        latency = (time.perf_counter() - started) * 1000
        chunks = [
            ScoredChunk(document=doc, score=float(score), retriever="sparse", rank=i)
            for i, (doc, score) in enumerate(ranked, start=1)
        ]
        return RetrievalResult(query=query, chunks=chunks, latency_ms=latency)

    return retrieve


# --------------------------------------------------------------------------
# Hybrid retrieval (RRF over dense + sparse).
# --------------------------------------------------------------------------
def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]],
    weights: list[float],
    rrf_k: int = config.RRF_K,
    top_k: int = config.TOP_K,
) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion — score = sum of weight / (rrf_k + rank).

    ``rankings`` is one ranked chunk list per retriever. Chunks are deduped by
    canonical ``chunk_id``.
    """
    scores: dict[str, dict] = {}
    for retriever_idx, ranking in enumerate(rankings):
        weight = weights[retriever_idx]
        for rank, chunk in enumerate(ranking, start=1):
            cid = _chunk_key(chunk.document)
            entry = scores.setdefault(cid, {"document": chunk.document, "score": 0.0})
            entry["score"] += weight / (rrf_k + rank)

    ranked = sorted(scores.values(), key=lambda e: -e["score"])[:top_k]
    return [
        ScoredChunk(
            document=entry["document"], score=entry["score"], retriever="hybrid", rank=i
        )
        for i, entry in enumerate(ranked, start=1)
    ]


def hybrid_retriever(
    strategy: str,
    k: int = config.TOP_K,
    weights: list[float] | None = None,
) -> Retriever:
    """Build a hybrid retriever: dense + sparse, merged with RRF."""
    weights = weights or config.HYBRID_WEIGHTS
    # Pull a generous candidate pool from each side before fusing.
    pool = max(k, config.TOP_K) * 4
    dense = dense_retriever(strategy, k=pool)
    sparse = sparse_retriever(strategy, k=pool)

    def retrieve(query: str) -> RetrievalResult:
        started = time.perf_counter()
        dense_result = dense(query)
        sparse_result = sparse(query)
        chunks = reciprocal_rank_fusion(
            [dense_result.chunks, sparse_result.chunks], weights, top_k=k
        )
        latency = (time.perf_counter() - started) * 1000
        return RetrievalResult(
            query=query,
            chunks=chunks,
            latency_ms=latency,
            metadata={
                "dense_count": len(dense_result.chunks),
                "sparse_count": len(sparse_result.chunks),
                "weights": weights,
            },
        )

    return retrieve


# --------------------------------------------------------------------------
# Metadata-aware retrieval — relevance-primary, with a bounded authority nudge.
# --------------------------------------------------------------------------
# How far (as a fraction of the full relevance range) a maximum authority
# difference is allowed to move a chunk. Small on purpose: a genuinely more
# relevant chunk stays on top; authority only decides near-ties.
_AUTHORITY_NUDGE = 0.12


def metadata_filtered_retriever(
    base_retriever: Retriever, prefer_authority: bool = True
) -> Retriever:
    """Wrap a retriever; re-rank relevance-primary with a small authority nudge.

    This is the retrieval half of the Q2 fix. The base retriever's relevance
    order is kept as the dominant signal — a chunk is re-ranked by

        blended = relevance_position + _AUTHORITY_NUDGE * (authority / max_authority)

    so when a stale low-authority FAQ chunk and an authoritative master-policy
    chunk are *comparably* relevant, the master chunk wins — but authority
    never overrides a real relevance gap. (The earlier version sorted purely by
    authority, which discarded relevance entirely.)
    """
    max_auth = max(config.AUTHORITY_RANK.values()) or 1

    def retrieve(query: str) -> RetrievalResult:
        base = base_retriever(query)
        if not prefer_authority or not base.chunks:
            return base

        n = len(base.chunks)
        blended: list[tuple[float, ScoredChunk]] = []
        for i, chunk in enumerate(base.chunks):
            # Relevance position: 1.0 for the top chunk, descending to ~0.
            relevance = (n - i) / n
            authority = config.AUTHORITY_RANK.get(
                chunk.document.metadata.get("source_authority"), 0
            )
            score = relevance + _AUTHORITY_NUDGE * (authority / max_auth)
            blended.append((score, chunk))

        # Stable sort keeps original relevance order among equal blended scores.
        blended.sort(key=lambda pair: pair[0], reverse=True)
        rekeyed = [
            ScoredChunk(
                document=c.document, score=c.score, retriever=c.retriever, rank=i
            )
            for i, (_, c) in enumerate(blended, start=1)
        ]
        return RetrievalResult(
            query=query,
            chunks=rekeyed,
            latency_ms=base.latency_ms,
            metadata={**base.metadata, "metadata_filtered": True},
        )

    return retrieve


# --------------------------------------------------------------------------
# Re-ranking wrapper (cross-encoder).
# --------------------------------------------------------------------------
def reranked_retriever(
    base_retriever: Retriever,
    initial_k: int = config.RERANK_INITIAL_K,
    final_k: int = config.RERANK_FINAL_K,
) -> Retriever:
    """Wrap a retriever: take ``initial_k`` candidates, cross-encode, return ``final_k``.

    The base retriever should be configured to return at least ``initial_k``
    candidates. Re-ranking adds ~100-300ms — the trade-off the session shows.
    """

    def retrieve(query: str) -> RetrievalResult:
        base = base_retriever(query)
        candidates = base.chunks[:initial_k]

        started = time.perf_counter()
        if candidates:
            pairs = [(query, c.document.page_content) for c in candidates]
            scores = _cross_encoder.predict(pairs)
            reranked = sorted(zip(candidates, scores), key=lambda p: -p[1])[:final_k]
        else:
            reranked = []
        latency = base.latency_ms + (time.perf_counter() - started) * 1000

        chunks = [
            ScoredChunk(
                document=chunk.document, score=float(score), retriever="reranked", rank=i
            )
            for i, (chunk, score) in enumerate(reranked, start=1)
        ]
        return RetrievalResult(
            query=query,
            chunks=chunks,
            latency_ms=latency,
            metadata={
                **base.metadata,
                "reranked_from": len(candidates),
                # Pre-rerank order, so the UI can show the rank-flip.
                "pre_rerank": [(c.rank, chunk_id(c.document)) for c in candidates],
            },
        )

    return retrieve
