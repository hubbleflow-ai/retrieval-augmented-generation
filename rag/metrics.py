"""
Retrieval metrics.

Score a retrieval against expected results. Used in B9 (the scoreboard) and in
the failure-locked tests.
"""

from __future__ import annotations

import math

from langchain_core.documents import Document


def chunk_id(doc: Document) -> str:
    """Canonical chunk identifier, comparable across retrieval and ground truth.

    Formats:
      - ``mmt_policy_master.pdf:4.3``                  (policy/partner clause)
      - ``mmt_policy_master.pdf:table:4.3 Fee Matrix`` (extracted table)
      - ``partner_terms/air_india_terms.pdf:Article II``
      - ``bookings.csv:IXG-284756``                    (structured row)
      - ``support_chats.json:CHT-000001``              (chat transcript)
      - ``01_how_to_cancel.html``                      (FAQ page)
    """
    meta = doc.metadata
    source = meta.get("source_file", "unknown")

    if meta.get("is_table"):
        return f"{source}:table:{meta.get('table_heading')}"
    if meta.get("source_type") == "booking":
        return f"{source}:{meta.get('booking_id')}"
    if meta.get("source_type") == "chat":
        return f"{source}:{meta.get('chat_id')}"
    if meta.get("source_type") == "faq":
        return source
    return f"{source}:{meta.get('section')}"


def hit_rate(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """Did any expected chunk appear in the retrieved set? Returns 0.0 or 1.0."""
    if not expected_ids:
        return 0.0
    return 1.0 if set(retrieved_ids) & set(expected_ids) else 0.0


def mrr(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """Mean reciprocal rank of the first expected hit."""
    expected = set(expected_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in expected:
            return 1.0 / rank
    return 0.0


def ndcg(retrieved_ids: list[str], expected_ids: list[str], k: int = 5) -> float:
    """Normalized discounted cumulative gain over the top-k (binary relevance)."""
    expected = set(expected_ids)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved_ids[:k], start=1)
        if item in expected
    )
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def score_pipeline(pipeline_key: str, queries: list) -> dict:
    """Run every canned query through a pipeline and return aggregate metrics.

    ``queries`` is the ``CannedQuery`` list from ``console.canned_queries``.
    Returns per-query rows plus the mean of each metric.
    """
    from rag import pipelines  # local import avoids a circular dependency

    rows = []
    for query in queries:
        result, _ = pipelines.run(pipeline_key, query.text)
        retrieved = [chunk_id(c.document) for c in result.chunks]
        rows.append(
            {
                "id": query.id,
                "query": query.text,
                "hit_rate": hit_rate(retrieved, query.expected_chunks),
                "mrr": mrr(retrieved, query.expected_chunks),
                "ndcg": ndcg(retrieved, query.expected_chunks),
            }
        )

    n = len(rows) or 1
    return {
        "pipeline": pipeline_key,
        "per_query": rows,
        "hit_rate": sum(r["hit_rate"] for r in rows) / n,
        "mrr": sum(r["mrr"] for r in rows) / n,
        "ndcg": sum(r["ndcg"] for r in rows) / n,
    }
