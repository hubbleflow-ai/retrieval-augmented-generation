"""
The five engineered demo queries, with expected chunks and failure modes.

This list drives the canned-query buttons in the console AND the failure-locked
tests in ``tests/``. The queries are ordered by where they get fixed in the
rebuild ladder — Q1 is fixed earliest, Q4 last; Q3 is never fixed (the bridge
to agents) and Q5 already works on naive RAG (the honest contrast).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CannedQuery:
    """An engineered query with its expected retrieval ground truth."""

    id: str                                       # 'Q1' ... 'Q5'
    label: str
    text: str
    failure_mode: str
    expected_chunks: list[str] = field(default_factory=list)  # canonical chunk IDs
    fixed_in_pipeline: str = ""                    # pipeline key that first fixes it


QUERIES: list[CannedQuery] = [
    CannedQuery(
        id="Q1",
        label="Fee-table lookup",
        text=(
            "What is the cancellation fee for a Pilgrimage international ticket "
            "if I cancel 30 hours before departure?"
        ),
        failure_mode=(
            "large fee table — naive chunking splits it and orphans the row "
            "from its column header, so a mid-column lookup can't be resolved"
        ),
        expected_chunks=["mmt_policy_master.pdf:table:4.3 Fee Matrix"],
        fixed_in_pipeline="B1_structured",
    ),
    CannedQuery(
        id="Q2",
        label="Convenience fee international?",
        text="I heard the convenience fee is refundable for international flights — is that right?",
        failure_mode=(
            "the question is casual; the answering clause (§7.2) is dry legalese — "
            "dense retrieval ranks §7.2 only #5, below four support chats (one of "
            "them giving the wrong answer), so the model wavers and usually abstains"
        ),
        expected_chunks=["mmt_policy_master.pdf:7.2"],
        fixed_in_pipeline="B2_query_transform",
    ),
    CannedQuery(
        id="Q3",
        label="Booking IXG-284756",
        text="Is booking IXG-284756 eligible for any refund if I cancel right now?",
        failure_mode=(
            "a booking ID is a meaningless token to embed; even BM25 sparse "
            "can't surface a single-token match — this is a lookup + join, not "
            "a retrieval problem, so no pipeline fixes it (the bridge to agents)"
        ),
        expected_chunks=[
            "bookings.csv:IXG-284756",
            "mmt_policy_master.pdf:4.3",
            "mmt_policy_master.pdf:6.1",
        ],
        fixed_in_pipeline="",
    ),
    CannedQuery(
        id="Q4",
        label="Family of 4 refund",
        text=(
            "Family of four flying Delhi-Goa on IndiGo Saver. Two of us are no-shows, "
            "the other two cancelled 3 hours before departure. What's our total refund?"
        ),
        failure_mode=(
            "a four-clause query — needs §2.4, §4.3, §6.1 and §7.2 at once; "
            "first-stage retrieval buries some clauses too deep to use"
        ),
        expected_chunks=[
            "mmt_policy_master.pdf:2.4",
            "mmt_policy_master.pdf:table:4.3 Fee Matrix",
            "mmt_policy_master.pdf:6.1",
            "mmt_policy_master.pdf:7.2",
        ],
        fixed_in_pipeline="B4_reranked",
    ),
    CannedQuery(
        id="Q5",
        label="Air India cancelled my flight",
        text="Air India cancelled my flight. Will I get my money back?",
        failure_mode=(
            "CONTRAST QUERY — naive RAG already answers this correctly. The Air "
            "India terms document directly states the credit-shell outcome and is "
            "easily retrieved by carrier name. Included to show naive RAG is not "
            "useless — it copes with simple, well-covered questions; it is the "
            "harder queries that break."
        ),
        expected_chunks=[
            "mmt_policy_master.pdf:1.2",
            "partner_terms/air_india_terms.pdf:Article II",
        ],
        fixed_in_pipeline="B0_naive",
    ),
]


def by_id(query_id: str) -> CannedQuery:
    """Look up a canned query by its id (e.g. 'Q1'). Raises if unknown."""
    for query in QUERIES:
        if query.id == query_id:
            return query
    raise KeyError(f"Unknown canned query {query_id!r}")
