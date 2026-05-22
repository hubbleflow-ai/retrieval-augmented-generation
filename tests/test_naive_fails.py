"""
Failure-locked assertions for the naive baseline.

Asserts that B0_naive genuinely fails Q1, Q2, Q4 and Q5. Q3 is excluded — the
naive pipeline may "pass" it via an honest "I don't have that information",
which is not the failure mode under test here.

If these tests start failing, the corpus or the naive pipeline has drifted
from the session's premise.
"""

from __future__ import annotations

import pytest

from console.canned_queries import QUERIES
from rag import metrics, pipelines


@pytest.mark.parametrize("q", [q for q in QUERIES if q.id != "Q3"], ids=lambda q: q.id)
def test_naive_fails(q):
    result, _ = pipelines.run("B0_naive", q.text)
    retrieved_ids = [metrics.chunk_id(c.document) for c in result.chunks]
    hit = metrics.hit_rate(retrieved_ids, q.expected_chunks)
    assert hit < 1.0, f"Naive pipeline unexpectedly succeeded on {q.id}"
