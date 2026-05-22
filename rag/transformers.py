"""
Query transformation strategies.

Transform the raw user query before retrieval. Each function takes the LLM as
an argument (never instantiates one) so they stay testable, and each falls
back to the original query if the LLM response cannot be parsed.

  - generate_multi_queries — B2 (multi-query option)
  - hyde_query             — B2 (Q5 fix), B5
  - decompose_query        — B5 (multi-hop bonus)
"""

from __future__ import annotations

import re

# Prompts are used verbatim — they match what the session script narrates.

MULTI_QUERY_PROMPT = """You are a customer-support search assistant. Given a customer
question, generate {n} alternative phrasings that mean the same thing but use different
vocabulary — some formal, some plain, some keyword-heavy. One phrasing per line. No
numbering, no preamble.

Question: {question}"""

HYDE_PROMPT = """You are writing a hypothetical answer to a customer question, as it
would appear in a formal policy document. Write 2-3 sentences. Use complete, formal
language. Do not say "I think" or "perhaps" — write it as if it were the authoritative
answer. The answer does not need to be factually correct; it needs to read like a
policy clause.

Question: {question}

Hypothetical policy clause:"""

DECOMPOSE_PROMPT = """Split this compound customer question into 2-4 atomic
sub-questions. Each sub-question should be answerable from a single section of a
policy document.

Original: {question}
Sub-questions, one per line:"""


def _llm_text(llm, prompt: str) -> str:
    """Invoke the LLM and return its text content."""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def _split_lines(raw: str) -> list[str]:
    """Split an LLM response into clean lines, stripping any numbering/bullets."""
    lines = []
    for line in raw.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def generate_multi_queries(query: str, llm, n: int = 4) -> list[str]:
    """Return the original query plus ``n`` LLM-generated paraphrases.

    On parse failure, returns ``[query]`` so retrieval still runs.
    """
    try:
        paraphrases = _split_lines(_llm_text(llm, MULTI_QUERY_PROMPT.format(n=n, question=query)))
    except Exception:  # noqa: BLE001 — any LLM/transport error falls back gracefully
        paraphrases = []
    return [query, *paraphrases[:n]] if paraphrases else [query]


def hyde_query(query: str, llm) -> str:
    """Generate a hypothetical formal policy clause to retrieve with.

    Drives Q5 — embedding a plausible, formally-worded answer surfaces the
    legalistic §1.2 precedence clause that the literal query never matches.
    Falls back to the original query if the LLM returns nothing usable.
    """
    try:
        text = _llm_text(llm, HYDE_PROMPT.format(question=query)).strip()
    except Exception:  # noqa: BLE001
        return query
    return text or query


_CONTEXTUALIZE_PROMPT = """Given the conversation so far and the customer's latest \
message, rewrite the latest message as a standalone question that can be understood \
without the history. Resolve references like "it", "that", "the booking", "the same \
flight". If the latest message is already standalone, return it unchanged. Return \
only the rewritten question, nothing else.

Conversation so far:
{history}

Latest message: {query}

Standalone question:"""


def contextualize_query(query: str, history: list[tuple[str, str]], llm) -> str:
    """Rewrite a follow-up into a standalone question using the conversation history.

    ``history`` is a list of ``(role, text)`` turns. With no history, the query is
    returned unchanged. Falls back to the original query on any LLM failure.
    """
    if not history:
        return query
    history_text = "\n".join(f"{role}: {text}" for role, text in history)
    try:
        text = _llm_text(
            llm, _CONTEXTUALIZE_PROMPT.format(history=history_text, query=query)
        ).strip()
    except Exception:  # noqa: BLE001
        return query
    return text or query


def decompose_query(query: str, llm) -> list[str]:
    """Split a compound query into atomic sub-questions.

    Drives the B5 multi-hop bonus. Falls back to ``[query]`` on any failure.
    """
    try:
        subs = _split_lines(_llm_text(llm, DECOMPOSE_PROMPT.format(question=query)))
    except Exception:  # noqa: BLE001
        subs = []
    return subs or [query]
