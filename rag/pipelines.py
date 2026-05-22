"""
The six named pipelines — the central file of the session.

Each forensics block of the script is one Pipeline. The console UI switcher is
literally ``list(PIPELINES.keys())``. Reading this one file shows the whole
rebuild ladder: what changed at each block, and which query it fixes.

  B0_naive            (script B4) — naive chunks + dense. The baseline failure.
  B1_structured       (script B5) — structure-aware chunks.          fixes Q1
  B2_query_transform  (script B6) — + HyDE query transformation.     fixes Q2
  B3_hybrid_metadata  (script B8) — + hybrid + metadata + conflict.  the Q3 wall
  B4_reranked         (script B7) — + cross-encoder re-ranking.      fixes Q4
  B5_full             (script B9) — everything + query decomposition. all robust

Queries are numbered by where they get fixed: Q1@B1, Q2@B2, Q4@B4; Q3 is
never fixed (the bridge to agents) and Q5 already works on naive RAG.

Pipelines are built lazily because constructing a retriever opens the index,
which only exists after ``indexer.build_indices`` has run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from langchain_core.documents import Document

from rag import config, retrievers, transformers
from rag.generation import (
    GroundedAnswer,
    Generator,
    basic_generator,
    build_chat_llm,
    conflict_aware_generator,
)
from rag.retrievers import RetrievalResult, Retriever, ScoredChunk, _chunk_key


@dataclass
class Pipeline:
    """A fully wired RAG pipeline."""

    name: str                                    # 'B0 · Naive RAG (baseline)'
    block: str                                   # 'B0' | 'B1' | ... | 'B5'
    description: str
    chunking_strategy: str                       # 'naive' | 'structure_aware'
    retrieve: Retriever
    generate: Generator
    query_transformer: Callable[[str], list[str]] | None = None


@dataclass
class PipelineSpec:
    """Metadata + lazy builder for a pipeline."""

    key: str
    name: str
    block: str
    description: str
    chunking_strategy: str
    build: Callable[[], Pipeline]


# Process-wide chat LLM, built once on first need.
_llm_cache: list = []


def _llm():
    """Return the shared Gemini chat model, constructing it on first use."""
    if not _llm_cache:
        _llm_cache.append(build_chat_llm())
    return _llm_cache[0]


# --------------------------------------------------------------------------
# The six pipeline builders — exact compositions from blueprint v2 Part 4.
# --------------------------------------------------------------------------
def build_b0_naive() -> Pipeline:
    """B0 — naive chunking + dense retrieval. The baseline failure."""
    return Pipeline(
        name="B0 · Naive RAG (baseline)",
        block="B0",
        description="Naive chunking + dense retrieval. Establishes the failures.",
        chunking_strategy="naive",
        retrieve=retrievers.dense_retriever("naive", k=5),
        generate=basic_generator(_llm()),
    )


def build_b1_structured() -> Pipeline:
    """B1 — structure-aware chunking. Fixes Q1 (table fragmentation)."""
    return Pipeline(
        name="B1 · Structure-aware chunking",
        block="B1",
        description="Structure-aware chunking + dense retrieval. Fixes Q1.",
        chunking_strategy="structure_aware",
        retrieve=retrievers.dense_retriever("structure_aware", k=config.GENERATION_K),
        generate=basic_generator(_llm()),
    )


def build_b2_query_transform() -> Pipeline:
    """B2 — + HyDE query transformation. Fixes Q2 (casual question, legalese clause)."""
    llm = _llm()
    return Pipeline(
        name="B2 · Query transformation (HyDE)",
        block="B2",
        description="Structure-aware + dense + HyDE query transformation. Fixes Q2.",
        chunking_strategy="structure_aware",
        retrieve=retrievers.dense_retriever("structure_aware", k=config.GENERATION_K),
        generate=basic_generator(llm),
        # Additive: keep the original query AND the HyDE hypothetical, so a
        # query the original phrasing retrieves well (e.g. a precise table
        # lookup) is never lost when HyDE rewrites it.
        query_transformer=lambda q: [q, transformers.hyde_query(q, llm)],
    )


def build_b3_hybrid_metadata() -> Pipeline:
    """B3 — + hybrid retrieval + metadata filtering + conflict-aware generation.

    This is the honest Q3 wall (script Block 8): BM25 sparse retrieval is the
    natural tool for an identifier lookup, yet even hybrid cannot reliably
    surface a record by its booking ID — the bridge to agents.
    """
    llm = _llm()
    hybrid = retrievers.hybrid_retriever("structure_aware", k=config.GENERATION_K)
    return Pipeline(
        name="B3 · Hybrid + Metadata",
        block="B3",
        description="Hybrid retrieval + metadata filtering + conflict-aware. The Q3 wall.",
        chunking_strategy="structure_aware",
        retrieve=retrievers.metadata_filtered_retriever(hybrid, prefer_authority=True),
        generate=conflict_aware_generator(llm),
        # Additive: keep the original query AND the HyDE hypothetical, so a
        # query the original phrasing retrieves well (e.g. a precise table
        # lookup) is never lost when HyDE rewrites it.
        query_transformer=lambda q: [q, transformers.hyde_query(q, llm)],
    )


def build_b4_reranked() -> Pipeline:
    """B4 — + cross-encoder re-ranking. Fixes Q4 (four-clause query: re-ranking
    surfaces clauses a bi-encoder buried too deep in the candidate pool)."""
    llm = _llm()
    hybrid = retrievers.hybrid_retriever("structure_aware", k=config.RERANK_INITIAL_K)
    return Pipeline(
        name="B4 · Cross-encoder re-ranking",
        block="B4",
        description="Hybrid (k=50) + cross-encoder re-ranking + conflict-aware. Fixes Q4.",
        chunking_strategy="structure_aware",
        retrieve=retrievers.reranked_retriever(hybrid, final_k=config.GENERATION_K),
        generate=conflict_aware_generator(llm),
        # Additive: keep the original query AND the HyDE hypothetical, so a
        # query the original phrasing retrieves well (e.g. a precise table
        # lookup) is never lost when HyDE rewrites it.
        query_transformer=lambda q: [q, transformers.hyde_query(q, llm)],
    )


def build_b5_full() -> Pipeline:
    """B5 — everything stacked + query decomposition for multi-hop robustness."""
    llm = _llm()
    hybrid = retrievers.hybrid_retriever("structure_aware", k=config.RERANK_INITIAL_K)
    filtered = retrievers.metadata_filtered_retriever(hybrid, prefer_authority=True)
    return Pipeline(
        name="B5 · Full rebuild (production-grade)",
        block="B5",
        description="Hybrid + metadata + re-ranking + query decomposition. All five robust.",
        chunking_strategy="structure_aware",
        retrieve=retrievers.reranked_retriever(filtered, final_k=config.GENERATION_K),
        generate=conflict_aware_generator(llm),
        # Additive: original query + the atomic sub-questions.
        query_transformer=lambda q: [q, *transformers.decompose_query(q, llm)],
    )


PIPELINES: dict[str, PipelineSpec] = {
    "B0_naive": PipelineSpec(
        key="B0_naive",
        name="B0 · Naive RAG (baseline)",
        block="B0",
        description="Naive chunking + dense retrieval. Establishes the failures.",
        chunking_strategy="naive",
        build=build_b0_naive,
    ),
    "B1_structured": PipelineSpec(
        key="B1_structured",
        name="B1 · Structure-aware chunking",
        block="B1",
        description="Structure-aware chunking + dense retrieval. Fixes Q1.",
        chunking_strategy="structure_aware",
        build=build_b1_structured,
    ),
    "B2_query_transform": PipelineSpec(
        key="B2_query_transform",
        name="B2 · Query transformation (HyDE)",
        block="B2",
        description="Structure-aware + dense + HyDE. Fixes Q2.",
        chunking_strategy="structure_aware",
        build=build_b2_query_transform,
    ),
    "B3_hybrid_metadata": PipelineSpec(
        key="B3_hybrid_metadata",
        name="B3 · Hybrid + Metadata",
        block="B3",
        description="Hybrid + metadata filtering + conflict-aware. The Q3 wall — agents bridge.",
        chunking_strategy="structure_aware",
        build=build_b3_hybrid_metadata,
    ),
    "B4_reranked": PipelineSpec(
        key="B4_reranked",
        name="B4 · Cross-encoder re-ranking",
        block="B4",
        description="Hybrid (k=50) + cross-encoder re-ranking. Fixes Q4.",
        chunking_strategy="structure_aware",
        build=build_b4_reranked,
    ),
    "B5_full": PipelineSpec(
        key="B5_full",
        name="B5 · Full rebuild (production-grade)",
        block="B5",
        description="Everything stacked + query decomposition. All five robust.",
        chunking_strategy="structure_aware",
        build=build_b5_full,
    ),
}


# Lazily built Pipeline objects, cached so each index is opened only once.
_cache: dict[str, Pipeline] = {}


def get(key: str) -> Pipeline:
    """Fetch a pipeline by key, building (and caching) it on first use."""
    if key not in PIPELINES:
        raise KeyError(f"Unknown pipeline {key!r}. Available: {', '.join(PIPELINES)}")
    if key not in _cache:
        _cache[key] = PIPELINES[key].build()
    return _cache[key]


def list_pipelines() -> list[tuple[str, str]]:
    """Return ``[(key, name), ...]`` in block order — used by the UI switcher."""
    return [(spec.key, spec.name) for spec in PIPELINES.values()]


def run(
    pipeline_key: str,
    query: str,
    history: list[tuple[str, str]] | None = None,
) -> tuple[RetrievalResult, GroundedAnswer]:
    """Run a pipeline end-to-end.

    Returns BOTH the retrieval trace and the grounded answer — the console
    renders both. If the pipeline has a query transformer, every transformed
    query is retrieved and the results are merged (deduped) before generation.

    ``history`` is an optional list of ``(role, text)`` conversation turns. When
    present, the latest query is first rewritten into a standalone question
    (so retrieval works on follow-ups like "what about the convenience fee?"),
    and the history is passed to the generator so the answer builds on it.
    The generator always sees the original ``query`` as the final turn.
    """
    pipeline = get(pipeline_key)

    # Resolve follow-up references against the conversation before retrieving.
    search_query = query
    if history:
        search_query = transformers.contextualize_query(query, history, _llm())

    queries = (
        pipeline.query_transformer(search_query)
        if pipeline.query_transformer
        else [search_query]
    )

    merged: list[ScoredChunk] = []
    seen: set[str] = set()
    total_latency = 0.0
    trace_metadata: dict = {}

    for sub_query in queries:
        result = pipeline.retrieve(sub_query)
        total_latency += result.latency_ms
        trace_metadata.update(result.metadata)
        for chunk in result.chunks:
            cid = _chunk_key(chunk.document)
            if cid not in seen:
                seen.add(cid)
                merged.append(chunk)

    # Cap the merged set — query transformers (decompose) can fan out into
    # many sub-queries; keep a generous but bounded set for the LLM to filter.
    merged = merged[: config.GENERATION_K * 2]

    # Re-index ranks so the merged trace stays 1-indexed and contiguous.
    chunks = [
        ScoredChunk(document=c.document, score=c.score, retriever=c.retriever, rank=i)
        for i, c in enumerate(merged, start=1)
    ]
    retrieval = RetrievalResult(
        query=query,
        chunks=chunks,
        latency_ms=total_latency,
        metadata={
            **trace_metadata,
            "pipeline": pipeline_key,
            "sub_queries": queries,
            "search_query": search_query,
        },
    )

    documents: list[Document] = [c.document for c in chunks]
    answer = pipeline.generate(query, documents, history)
    return retrieval, answer
