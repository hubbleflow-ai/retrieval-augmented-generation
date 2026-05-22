"""
Success assertions for the full rebuild.

Mirror of ``test_naive_fails`` — asserts that B5_full retrieves the expected
chunks for all five engineered queries, and ranks them high enough to be
usable. These MUST pass after the rebuild.
"""

from __future__ import annotations

import pytest

from console.canned_queries import QUERIES
from rag import metrics, pipelines


@pytest.mark.parametrize("q", QUERIES, ids=lambda q: q.id)
def test_rebuild_succeeds(q):
    result, _ = pipelines.run("B5_full", q.text)
    retrieved_ids = [metrics.chunk_id(c.document) for c in result.chunks]
    assert metrics.hit_rate(retrieved_ids, q.expected_chunks) == 1.0, \
        f"B5_full failed on {q.id}"
    assert metrics.mrr(retrieved_ids, q.expected_chunks) >= 0.5, \
        f"B5_full ranked expected chunk too low for {q.id}"
