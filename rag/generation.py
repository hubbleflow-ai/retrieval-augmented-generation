"""
Grounded answer generation.

Two generators:
  - ``basic_generator``         — B0, B1, B2. Simple grounded prompt.
  - ``conflict_aware_generator`` — B3, B4, B5. Surfaces source authority and
    dates, and is instructed to prefer higher-authority, more-recent sources
    when chunks conflict. This is the generation half of the Q2 fix.

The structured fields (answer/sources/confidence/requires_human) are produced
via Gemini's native structured output (``with_structured_output``) — NOT by
asking for JSON in the prompt and regex-parsing it, which truncates and
mis-parses and produced false "flagged for a human" results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from rag import config

Generator = Callable[[str, "list[Document]"], "GroundedAnswer"]


@dataclass
class GroundedAnswer:
    """An answer grounded in retrieved context."""

    answer: str
    sources: list[Document] = field(default_factory=list)
    confidence: float = 0.0
    requires_human: bool = False


class _AnswerSchema(BaseModel):
    """The structured shape the LLM fills via Gemini's native JSON mode."""

    answer: str = Field(
        description="The grounded answer. If the context does not support an "
        "answer, this must be 'I don't have that information'."
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Section numbers or source files actually relied on.",
    )
    confidence: float = Field(
        description="Confidence from 0.0 to 1.0 that the answer is correct and "
        "fully grounded in the context."
    )
    requires_human: bool = Field(
        description="True if the context does not support a confident answer "
        "and the query should be escalated to a human agent."
    )


# --------------------------------------------------------------------------
# Prompts. The "I don't have that information" line is load-bearing — it is
# the strongest hallucination defence in the pipeline. Do not soften it.
# --------------------------------------------------------------------------
SYSTEM = """You are MakeMyTrip's customer support assistant.

Use ONLY the context provided below to answer the question.
If the answer is not in the context, say "I don't have that information"
and set requires_human to true. Do not guess.

Cite the specific section number or source file you relied on."""

SYSTEM_CONFLICT = """You are MakeMyTrip's customer support assistant. Use ONLY the
context below to answer the customer's question.

Each context chunk has metadata showing its source authority and last_updated date.
When chunks conflict on the same subject, prefer:
  1. higher authority (master > partner > faq > chat),
  2. more recent date.
If conflicts remain after this, surface the conflict explicitly and indicate which
source you relied on, and why.

If the answer is not in the context, say "I don't have that information."

Cite the specific section number and date of the source you used."""

_USER = """Context:
{context}

Question: {question}"""


def build_chat_llm():
    """Construct the Gemini chat model used for generation and transforms.

    Uses Vertex AI (``ChatVertexAI``) or AI Studio (``ChatGoogleGenerativeAI``)
    per ``config.RAG_BACKEND``.
    """
    if config.USE_VERTEX:
        import warnings

        from langchain_google_vertexai import ChatVertexAI

        # Deprecation-warned but still the working Vertex chat path.
        warnings.filterwarnings("ignore", message=".*ChatVertexAI.*")
        return ChatVertexAI(
            model=config.GEMINI_CHAT_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            project=config.GCP_PROJECT,
            location=config.GCP_LOCATION,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=config.GEMINI_CHAT_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
    )


def _format_basic(chunks: list[Document]) -> str:
    """Render chunks into a numbered, citable context block."""
    blocks = []
    for i, doc in enumerate(chunks, start=1):
        meta = doc.metadata
        cite = meta.get("source_file", "unknown")
        if meta.get("section"):
            cite += f" §{meta['section']}"
        elif meta.get("page"):
            cite += f" p.{meta['page']}"
        blocks.append(f"[{i}] ({cite})\n{doc.page_content}")
    return "\n\n".join(blocks) if blocks else "(no context retrieved)"


def format_with_metadata(chunks: list[Document]) -> str:
    """Render chunks with their authority + date metadata exposed to the LLM."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        meta = c.metadata
        header = (
            f"[chunk {i}] source={meta.get('source_type')} "
            f"authority={meta.get('source_authority')} "
            f"updated={meta.get('last_updated', 'unknown')}"
        )
        parts.append(f"{header}\n{c.page_content}")
    return "\n\n".join(parts) if parts else "(no context retrieved)"


def _make_generator(llm, system: str, formatter: Callable[[list[Document]], str]) -> Generator:
    """Build a generator bound to ``llm`` with a given system prompt + formatter.

    Uses ``with_structured_output`` so the answer fields come back as a typed
    object — no JSON string to truncate or mis-parse.
    """
    structured = llm.with_structured_output(_AnswerSchema)

    def generate(
        query: str,
        chunks: list[Document],
        history: list[tuple[str, str]] | None = None,
    ) -> GroundedAnswer:
        # Prior conversation turns are passed as real chat messages so the
        # answer can build on what was already said.
        prompt: list[tuple[str, str]] = [("system", system)]
        for role, text in history or []:
            prompt.append(("human" if role == "user" else "ai", text))
        prompt.append(
            ("human", _USER.format(context=formatter(chunks), question=query))
        )
        try:
            result = structured.invoke(prompt)
        except Exception as exc:  # noqa: BLE001 — surface a generation error honestly
            return GroundedAnswer(
                answer=f"(generation failed: {exc})",
                sources=chunks,
                confidence=0.0,
                requires_human=True,
            )

        if result is None:
            return GroundedAnswer(
                answer="I don't have that information",
                sources=chunks,
                confidence=0.0,
                requires_human=True,
            )

        return GroundedAnswer(
            answer=result.answer or "",
            sources=chunks,
            confidence=float(result.confidence or 0.0),
            requires_human=bool(result.requires_human),
        )

    return generate


def basic_generator(llm) -> Generator:
    """Simple grounded generator — used by B0, B1, B2."""
    return _make_generator(llm, SYSTEM, _format_basic)


def conflict_aware_generator(llm) -> Generator:
    """Conflict-aware generator — used by B3, B4, B5.

    Exposes each chunk's authority + date and is instructed to resolve
    cross-source contradictions in favour of higher-authority, more-recent
    sources. The generation half of the Q2 fix.
    """
    return _make_generator(llm, SYSTEM_CONFLICT, format_with_metadata)
