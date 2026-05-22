"""
Pure-function renderers for the console's trace and answer panels.

Each function returns a markdown string; `app.py` stays short by delegating
all formatting here.
"""

from __future__ import annotations

from rag.generation import GroundedAnswer
from rag.retrievers import RetrievalResult, ScoredChunk

_PREVIEW_CHARS = 120


def _preview(text: str) -> str:
    """First ~120 chars of chunk content, whitespace-collapsed."""
    flat = " ".join(text.split())
    return flat[:_PREVIEW_CHARS] + ("…" if len(flat) > _PREVIEW_CHARS else "")


def _source_label(chunk: ScoredChunk) -> str:
    """Human-readable source: file + section/page."""
    meta = chunk.document.metadata
    label = meta.get("source_file", "unknown")
    if meta.get("is_table"):
        return f"{label} · table: {meta.get('table_heading')}"
    if meta.get("section"):
        return f"{label} §{meta['section']}"
    if meta.get("page"):
        return f"{label} p.{meta['page']}"
    return label


def render_chunk_card(chunk: ScoredChunk) -> str:
    """Markdown for one retrieved chunk."""
    return (
        f"**#{chunk.rank}** · score **{chunk.score:.4f}** · _{chunk.retriever}_\n\n"
        f"`{_source_label(chunk)}`\n\n"
        f"{_preview(chunk.document.page_content)}"
    )


def render_trace(result: RetrievalResult) -> str:
    """Markdown for the side trace panel — latency, chunks, filtered-out items."""
    lines = ["### Retrieval trace"]
    if result.metadata.get("pipeline"):
        lines.append(f"- **Pipeline:** {result.metadata['pipeline']}")
    lines += [
        f"- **Query:** {result.query}",
        f"- **Latency:** {result.latency_ms:.1f} ms",
        f"- **Chunks returned:** {len(result.chunks)}",
    ]

    sub_queries = result.metadata.get("sub_queries")
    if sub_queries and len(sub_queries) > 1:
        lines.append(f"- **Sub-queries:** {len(sub_queries)}")

    lines.append("\n---\n")
    for chunk in result.chunks:
        lines.append(render_chunk_card(chunk))
        lines.append("")

    # Chunks dropped by a metadata filter (B3+) — shown greyed out.
    filtered_out = result.metadata.get("filtered_out") or []
    if filtered_out:
        lines.append("---\n#### Filtered out by metadata")
        for chunk in filtered_out:
            lines.append(f"- ~~`{_source_label(chunk)}` (score {chunk.score:.4f})~~")

    # Pre-rerank order (B4+) — so the rank-flip is visible.
    pre_rerank = result.metadata.get("pre_rerank")
    if pre_rerank:
        lines.append("---\n#### Before re-ranking")
        for rank, key in pre_rerank[:10]:
            lines.append(f"- was #{rank}: `{key}`")

    return "\n".join(lines)


def render_answer(answer: GroundedAnswer) -> str:
    """Markdown for the main answer message, with citations and flags."""
    lines = [answer.answer, ""]

    cited = {
        m.get("source_file")
        for m in (doc.metadata for doc in answer.sources)
        if m.get("source_file")
    }
    if cited:
        lines.append("**Sources:** " + ", ".join(f"`{c}`" for c in sorted(cited)))

    lines.append(f"**Confidence:** {answer.confidence:.2f}")
    if answer.requires_human:
        lines.append("> ⚠️ **Flagged for a human agent.**")
    return "\n".join(lines)


def render_comparison(prev: RetrievalResult, curr: RetrievalResult) -> str:
    """Side-by-side diff of two retrievals — for the 'compare to previous' view."""
    def ids(result: RetrievalResult) -> list[str]:
        return [_source_label(c) for c in result.chunks]

    prev_ids, curr_ids = ids(prev), ids(curr)
    gained = [c for c in curr_ids if c not in prev_ids]
    lost = [c for c in prev_ids if c not in curr_ids]

    lines = [
        "### Comparison with previous retrieval",
        f"- **Latency:** {prev.latency_ms:.1f} ms → {curr.latency_ms:.1f} ms",
        f"- **Newly retrieved:** {', '.join(f'`{c}`' for c in gained) or '—'}",
        f"- **No longer retrieved:** {', '.join(f'`{c}`' for c in lost) or '—'}",
    ]
    return "\n".join(lines)
