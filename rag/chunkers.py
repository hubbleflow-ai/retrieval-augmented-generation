"""
Two chunking strategies.

``naive`` (B0) treats every document type identically with a recursive
character splitter — which destroys PDF tables and dilutes chat signal. That
is the point: it is the baseline failure.

``structure_aware`` (B1+) extracts PDF tables separately as markdown, splits
prose on section boundaries, and trusts the loader's per-type granularity for
everything else.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config
from rag.loaders import (
    _ARTICLE_RE,
    _SECTION_14_RE,
    _SECTION_RE,
    _WORKED_EXAMPLES_RE,
    _first_partner_section,
    _first_section,
)

_NAIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
# Section headings get top priority so the structure-aware splitter prefers to
# break between clauses rather than mid-clause.
_SECTION_SEPARATORS = ["\n\n\n", "\n\n", "\n", ". ", " ", ""]

# A *heading* is a line that STARTS with a section number/article and a
# capitalised title — distinct from a mid-sentence cross-reference like
# "see §4.3". Section metadata is derived from these, not from any number.
_POLICY_HEADING_RE = re.compile(r"(?m)^[ \t]*(\d+\.\d+)\s+[A-Z]")
_PARTNER_HEADING_RE = re.compile(r"(?m)^[ \t]*(Article\s+[IVXLCM]+)\b")


def _heading_segments(text: str, heading_re: re.Pattern) -> list[tuple[str | None, str]]:
    """Split ``text`` at heading lines into ``(section, segment_text)`` pieces.

    Every segment from a heading onward is tagged with that heading's section;
    any text before the first heading is tagged ``None`` (caller carries the
    section forward from the previous page).
    """
    matches = list(heading_re.finditer(text))
    if not matches:
        return [(None, text)]

    segments: list[tuple[str | None, str]] = []
    if matches[0].start() > 0:
        segments.append((None, text[: matches[0].start()]))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segments.append((match.group(1).strip(), text[match.start() : end]))
    return segments


def _tag(docs: list[Document], strategy: str) -> list[Document]:
    """Stamp every chunk with the strategy that produced it."""
    for doc in docs:
        doc.metadata["chunking_strategy"] = strategy
    return docs


def chunk_naive(docs: list[Document]) -> list[Document]:
    """Recursive character split — 1000 chars, 200 overlap, every type alike.

    The uniform treatment is deliberate: tables and chats get mangled exactly
    as they would in a careless production pipeline.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=_NAIVE_SEPARATORS,
    )
    return _tag(splitter.split_documents(docs), "naive")


def _pdf_path_for(doc: Document) -> Path | None:
    """Resolve the on-disk PDF path a policy/partner Document came from."""
    source_type = doc.metadata.get("source_type")
    source_file = doc.metadata.get("source_file", "")
    if source_type == "policy":
        return config.POLICY_PDF
    if source_type == "partner_terms":
        # source_file carries the 'partner_terms/' prefix.
        return config.DATA_DIR / source_file
    return None


def _clean_heading(heading: str) -> str:
    """Tidy a detected heading: drop parentheticals, collapse whitespace.

    Keeps headings stable as chunk identifiers — e.g.
    "4.3 Fee Matrix (Domestic and International)" -> "4.3 Fee Matrix".
    """
    no_parens = re.sub(r"\s*\([^)]*\)\s*", " ", heading)
    return " ".join(no_parens.split()).strip()


def _render_markdown_table(rows: list[list[object]]) -> str:
    """Render a table as a markdown pipe table so the LLM can read it."""
    def clean(cell: object) -> str:
        text = str(cell or "").replace("\n", " ").strip()
        return text or " "  # never emit an empty cell

    header = rows[0]
    lines = [
        "| " + " | ".join(clean(c) for c in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(clean(c) for c in row) + " |")
    return "\n".join(lines)


def _nearest_heading(words: list[dict], table_top: float) -> str | None:
    """Find the nearest section-style heading above a table on the page."""
    lines: dict[int, list[dict]] = defaultdict(list)
    for word in words:
        if word["bottom"] <= table_top:
            lines[round(word["top"])].append(word)

    heading: str | None = None
    for top in sorted(lines):
        text = " ".join(w["text"] for w in sorted(lines[top], key=lambda w: w["x0"]))
        if _SECTION_RE.search(text) or _ARTICLE_RE.search(text):
            heading = text.strip()
    return heading


def _filled_cells(row: list) -> int:
    """Count non-empty cells in a row."""
    return sum(1 for c in row if str(c or "").strip())


def _is_real_table(rows: list[list]) -> bool:
    """Reject pdfplumber's false positives — prose it mistook for a table.

    A real table has at least 2 rows, at least 2 columns, and at least 2 rows
    that actually contain 2+ filled cells (a grid, not a column of prose).
    """
    if len(rows) < 2 or len(rows[0]) < 2:
        return False
    return sum(1 for r in rows if _filled_cells(r) >= 2) >= 2


def _worked_example_pages(pdf) -> set[int]:
    """Return the 0-indexed pages spanning the §13 worked-examples appendix."""
    texts = [(p.extract_text() or "") for p in pdf.pages]
    start = next(
        (
            i
            for i, t in enumerate(texts)
            if _WORKED_EXAMPLES_RE.search(t) or "Worked Examples (Appendix)" in t
        ),
        None,
    )
    if start is None:
        return set()
    end = next(
        (i for i in range(start + 1, len(texts)) if _SECTION_14_RE.search(texts[i])),
        len(texts),
    )
    return set(range(start, end))


def extract_tables_with_context(pdf_path: Path) -> list[Document]:
    """Extract every real table from a PDF as its own markdown Document.

    pdfplumber over-detects, so ``_is_real_table`` rejects prose misread as a
    table. The §13 worked-examples appendix is skipped (it is excluded from the
    corpus). Each surviving table is rendered as a markdown pipe table, tagged
    ``is_table=True``, and given the nearest section heading found above it.
    """
    is_policy = pdf_path == config.POLICY_PDF
    source_file = (
        pdf_path.name if is_policy else f"partner_terms/{pdf_path.name}"
    )
    table_docs: list[Document] = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        skip_pages = _worked_example_pages(pdf) if is_policy else set()
        for page_idx, page in enumerate(pdf.pages):
            if page_idx in skip_pages:
                continue
            page_no = page_idx + 1
            words = page.extract_words()
            for table in page.find_tables():
                rows = [
                    list(row)
                    for row in (table.extract() or [])
                    if row and any(str(c or "").strip() for c in row)
                ]
                if not _is_real_table(rows):
                    continue

                raw_heading = _nearest_heading(words, table.bbox[1])
                heading = _clean_heading(raw_heading) if raw_heading else None
                markdown = _render_markdown_table(rows)
                section = _first_partner_section(heading or "") if not is_policy \
                    else _first_section(heading or "")

                table_docs.append(
                    Document(
                        page_content=(
                            f"{heading}\n\n{markdown}" if heading else markdown
                        ),
                        metadata={
                            "source_type": "policy" if is_policy else "partner_terms",
                            "source_authority": "master" if is_policy else "partner",
                            "source_file": source_file,
                            "page": page_no,
                            "is_table": True,
                            "table_heading": heading,
                            "section": section,
                        },
                    )
                )
    return table_docs


def _section_aware_prose_chunks(pdf_docs: list[Document]) -> list[Document]:
    """Chunk policy/partner prose so every chunk carries its true section.

    Pages of each file are processed in order; the text is split at heading
    lines first (so each piece belongs to exactly one section), the section is
    carried forward across pages, and only then is each section split by size.
    """
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=_SECTION_SEPARATORS,
    )

    pages_by_file: dict[str, list[Document]] = defaultdict(list)
    for doc in pdf_docs:
        pages_by_file[doc.metadata.get("source_file", "?")].append(doc)

    chunks: list[Document] = []
    for pages in pages_by_file.values():
        pages.sort(key=lambda d: d.metadata.get("page", 0))
        is_partner = pages[0].metadata.get("source_type") == "partner_terms"
        heading_re = _PARTNER_HEADING_RE if is_partner else _POLICY_HEADING_RE

        carried: str | None = None
        for doc in pages:
            for section, segment in _heading_segments(doc.page_content, heading_re):
                if section:
                    carried = section
                if not segment.strip():
                    continue
                seg_doc = Document(
                    page_content=segment,
                    metadata={**doc.metadata, "section": section or carried},
                )
                chunks.extend(size_splitter.split_documents([seg_doc]))
    return chunks


def chunk_structure_aware(docs: list[Document]) -> list[Document]:
    """Per-type chunking that preserves tables and section structure.

    Policy/partner PDFs: tables extracted separately as markdown; prose split
    on section-respecting separators. FAQ, chats and bookings pass through —
    the loader already chunked them at the right granularity.
    """
    by_type: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        by_type[doc.metadata.get("source_type", "unknown")].append(doc)

    output: list[Document] = []

    # 1. Policy + partner PDFs — tables, then section-respecting prose.
    pdf_docs = by_type.get("policy", []) + by_type.get("partner_terms", [])
    seen_pdfs: set[Path] = set()
    for doc in pdf_docs:
        pdf_path = _pdf_path_for(doc)
        if pdf_path and pdf_path.exists() and pdf_path not in seen_pdfs:
            seen_pdfs.add(pdf_path)
            output.extend(extract_tables_with_context(pdf_path))

    output.extend(_section_aware_prose_chunks(pdf_docs))

    # 2. FAQ, chats, bookings — already at the right granularity.
    for source_type in ("faq", "chat", "booking"):
        output.extend(by_type.get(source_type, []))

    return _tag(output, "structure_aware")


_STRATEGIES: dict[str, Callable[[list[Document]], list[Document]]] = {
    "naive": chunk_naive,
    "structure_aware": chunk_structure_aware,
}


def get(name: str) -> Callable[[list[Document]], list[Document]]:
    """Look up a chunking strategy by name. Raises on an unknown name."""
    try:
        return _STRATEGIES[name]
    except KeyError:
        raise KeyError(
            f"Unknown chunking strategy {name!r}. "
            f"Available: {', '.join(_STRATEGIES)}"
        ) from None
