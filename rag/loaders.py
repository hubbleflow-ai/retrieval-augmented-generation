"""
Load each of the 5 corpus sources into LangChain ``Document`` objects with
rich, consistent metadata.

The metadata is load-bearing: ``source_type``, ``source_authority``,
``source_file``, ``last_updated`` and ``carrier`` are what make downstream
metadata filtering possible. The script's Q2 fix (B7) depends on
``source_authority`` + ``last_updated``; the Q4 fix (B8) depends on chats
being loaded as exchange-pairs rather than whole transcripts.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from pypdf import PdfReader
from rich.console import Console
from rich.table import Table

from rag import config

_console = Console()

# Master policy headings look like "4.3"; partner terms (e.g. Air India) use
# "Article II". Both are captured into metadata['section'].
_SECTION_RE = re.compile(r"§?\s*(\d+\.\d+)")
_ARTICLE_RE = re.compile(r"\bArticle\s+([IVXLC]+)\b")

# Templated support chats differ only by booking ID or numbers; chat dedup
# keys on a normalised form with those masked so near-identical exchanges
# collapse to a single Document.
_CHAT_NORM_RE = re.compile(r"IXG-\d+|\d+")

# Carrier name lookup, keyed by a substring of the partner-terms filename.
_CARRIER_BY_FILENAME = {
    "indigo": "IndiGo",
    "air_india": "Air India",
    "vistara": "Vistara",
}

# The §13 "Worked Examples (Appendix)" is an answer key — it spoon-feeds
# fully-worked refund calculations that mirror the engineered queries. The
# policy itself says the operative provisions are §2–§12 and §13 is merely
# illustrative, so it is excluded from the indexed corpus.
_WORKED_EXAMPLES_RE = re.compile(r"(?m)^\s*13\.\s+Worked Examples")
_SECTION_14_RE = re.compile(r"(?m)^\s*14\.\s+[A-Z]")


def _without_worked_examples(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop the contiguous run of pages making up the §13 worked-examples appendix."""
    start = next(
        (
            i
            for i, (_, text) in enumerate(pages)
            if _WORKED_EXAMPLES_RE.search(text) or "Worked Examples (Appendix)" in text
        ),
        None,
    )
    if start is None:
        return pages
    end = next(
        (i for i in range(start + 1, len(pages)) if _SECTION_14_RE.search(pages[i][1])),
        len(pages),
    )
    return pages[:start] + pages[end:]


def _first_section(text: str) -> str | None:
    """Return the first ``N.N`` section number found in ``text``, or None."""
    match = _SECTION_RE.search(text)
    return match.group(1) if match else None


def _first_partner_section(text: str) -> str | None:
    """Return the first partner-terms section heading ("Article II" or "N.N")."""
    article = _ARTICLE_RE.search(text)
    if article:
        return f"Article {article.group(1)}"
    return _first_section(text)


def _read_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Return ``(page_number, text)`` pairs (1-indexed) for a PDF."""
    reader = PdfReader(str(path))
    return [(i, (page.extract_text() or "")) for i, page in enumerate(reader.pages, start=1)]


def load_master_policy() -> list[Document]:
    """Load the master refund/cancellation policy — one Document per page.

    The §13 worked-examples appendix is excluded (see ``_without_worked_examples``).
    """
    docs: list[Document] = []
    for page_no, text in _without_worked_examples(_read_pdf_pages(config.POLICY_PDF)):
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source_type": "policy",
                    "source_authority": "master",
                    "source_file": config.POLICY_PDF.name,
                    "last_updated": "2026-04-01",
                    "carrier": None,
                    "page": page_no,
                    "section": _first_section(text),
                },
            )
        )
    return docs


def load_partner_terms() -> list[Document]:
    """Load the three partner-airline terms PDFs — one Document per page.

    The partner terms can override the master policy; ``source_authority`` is
    ``'partner'`` so B3+ can express that precedence. ``source_file`` keeps the
    ``partner_terms/`` prefix so chunk IDs are unambiguous.
    """
    docs: list[Document] = []
    for pdf_path in sorted(config.PARTNER_TERMS_DIR.glob("*.pdf")):
        stem = pdf_path.stem.lower()
        carrier = next(
            (name for key, name in _CARRIER_BY_FILENAME.items() if key in stem),
            None,
        )
        for page_no, text in _read_pdf_pages(pdf_path):
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_type": "partner_terms",
                        "source_authority": "partner",
                        "source_file": f"partner_terms/{pdf_path.name}",
                        "last_updated": "2026-01-01",
                        "carrier": carrier,
                        "page": page_no,
                        "section": _first_partner_section(text),
                    },
                )
            )
    return docs


def load_faq() -> list[Document]:
    """Load the six FAQ HTML pages — one Document per file.

    The FAQ is deliberately stale; ``last_updated`` is read from the
    ``last-updated`` meta tag. The staleness MUST live in metadata — that is
    what makes Q2 fixable in B7.
    """
    docs: list[Document] = []
    for html_path in sorted(config.FAQ_DIR.glob("*.html")):
        soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "lxml")

        meta = soup.find("meta", attrs={"name": "last-updated"})
        last_updated = meta["content"].strip() if meta and meta.get("content") else "2024-09-18"

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else html_path.stem

        text = soup.get_text(separator="\n", strip=True)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source_type": "faq",
                    "source_authority": "faq",
                    "source_file": html_path.name,
                    "last_updated": last_updated,
                    "carrier": None,
                    "title": title,
                },
            )
        )
    return docs


def load_chats() -> list[Document]:
    """Load support transcripts as one Document per customer/agent EXCHANGE.

    Each transcript's messages are walked; every customer turn is paired with
    the agent's full reply (all consecutive agent messages up to the next
    customer turn) and emitted as one Document. This exchange granularity is
    what makes Q4's fix possible — later stages can filter by ``resolved``
    status or ``satisfaction_score``.

    Near-duplicate exchanges are dropped: the synthetic corpus templates many
    pleasantries and stock replies, varying only the booking ID or numbers
    (e.g. dozens of "...you missed the 7:15 AM departure" no-show chats). Dedup
    keys on a normalised form (IDs and digits masked) so these collapse to one
    — otherwise near-identical text becomes near-identical vectors and floods
    retrieval with copies of a single exchange.
    """
    transcripts = json.loads(config.CHATS_JSON.read_text(encoding="utf-8"))
    docs: list[Document] = []
    seen_content: set[str] = set()

    for transcript in transcripts:
        chat_id = transcript.get("chat_id")
        started_at = transcript.get("started_at", "")
        last_updated = started_at[:10] if started_at else None
        messages = transcript.get("messages", [])

        exchange_index = 0
        for i, message in enumerate(messages):
            if message.get("role") != "customer":
                continue
            # Capture the agent's FULL reply — every consecutive agent message
            # up to the next customer turn. Agents often send 2-3 messages in a
            # row; taking only the first would drop content (e.g. the Q4 seed).
            agent_texts: list[str] = []
            for m in messages[i + 1 :]:
                if m.get("role") == "customer":
                    break
                if m.get("role") == "agent":
                    agent_texts.append(m.get("text", ""))
            if not agent_texts:
                continue

            content = (
                f"Customer: {message.get('text', '')}\n"
                f"Agent: {' '.join(agent_texts)}"
            )
            # Normalised key: mask booking IDs and digits so templated
            # exchanges that differ only by ID/number collapse to one.
            norm_key = _CHAT_NORM_RE.sub("#", content.lower())
            if norm_key in seen_content:
                continue  # drop a near-duplicate exchange
            seen_content.add(norm_key)
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_type": "chat",
                        "source_authority": "chat",
                        "source_file": config.CHATS_JSON.name,
                        "last_updated": last_updated,
                        "carrier": None,
                        "chat_id": chat_id,
                        "exchange_index": exchange_index,
                        "resolved": transcript.get("resolved"),
                        "satisfaction_score": transcript.get("satisfaction_score"),
                    },
                )
            )
            exchange_index += 1

    return docs


def load_bookings() -> list[Document]:
    """Load the bookings CSV — one Document per row.

    Identifying fields are promoted into metadata so sparse retrieval can
    locate a booking by its (semantically meaningless) ID.
    """
    docs: list[Document] = []
    with config.BOOKINGS_CSV.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            content = "\n".join(f"{key}: {value}" for key, value in row.items())
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_type": "booking",
                        "source_authority": "structured",
                        "source_file": config.BOOKINGS_CSV.name,
                        "last_updated": row.get("booking_date"),
                        "carrier": row.get("airline"),
                        "booking_id": row.get("booking_id"),
                        "customer_name": row.get("customer_name"),
                        "pnr": row.get("pnr"),
                        "airline": row.get("airline"),
                        "fare_class": row.get("fare_class"),
                        "route": row.get("route"),
                        "status": row.get("status"),
                    },
                )
            )
    return docs


def load_all() -> list[Document]:
    """Load every source as a single flat list of Documents."""
    return [
        *load_master_policy(),
        *load_partner_terms(),
        *load_faq(),
        *load_chats(),
        *load_bookings(),
    ]


def summarize(docs: list[Document]) -> None:
    """Print a count + average-length table, grouped by ``source_type``."""
    by_type: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        by_type[doc.metadata.get("source_type", "unknown")].append(doc)

    table = Table(title="Corpus summary", header_style="bold")
    table.add_column("Source type")
    table.add_column("Documents", justify="right")
    table.add_column("Avg chars", justify="right")
    table.add_column("Total chars", justify="right")

    for name in sorted(by_type):
        group = by_type[name]
        total = sum(len(d.page_content) for d in group)
        avg = total // len(group) if group else 0
        table.add_row(name, str(len(group)), str(avg), str(total))

    table.add_section()
    grand = sum(len(d.page_content) for d in docs)
    table.add_row("[bold]all", f"[bold]{len(docs)}", "", f"[bold]{grand}")
    _console.print(table)
