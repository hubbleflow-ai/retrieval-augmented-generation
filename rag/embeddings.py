"""
Task-typed Gemini embeddings.

Two factory functions — one for stored documents, one for user queries —
because Gemini optimizes the two directions differently. Both MUST use the
same model and dimensionality; mixing either is the most common production
RAG bug.

Backend (``config.RAG_BACKEND``):
  - ``ai_studio`` — Generative Language API. ``gemini-embedding-001`` defaults
    to 3072 dims; we pin it to ``config.EMBED_DIM`` (768) so the script's B2
    "print the embedding vector" demo shows exactly 768 numbers.
  - ``vertex``    — Vertex AI. ``VertexAIEmbeddings`` routes the document vs
    query task type per method (embed_documents / embed_query), so one
    instance serves both directions.
"""

from __future__ import annotations

import warnings

from rag import config


def _vertex_embeddings():
    """Build a Vertex AI embedding client, pinned to ``config.EMBED_DIM`` dims."""
    from langchain_google_vertexai import VertexAIEmbeddings

    # VertexAIEmbeddings is deprecation-warned but still the working Vertex
    # path; silence the warning so it doesn't clutter indexer/console output.
    warnings.filterwarnings("ignore", message=".*VertexAIEmbeddings.*")
    return VertexAIEmbeddings(
        model_name=config.GEMINI_EMBED_MODEL,
        project=config.GCP_PROJECT,
        location=config.GCP_LOCATION,
        dimensions=config.EMBED_DIM,
    )


def document_embeddings():
    """Embeddings for stored chunks — task type RETRIEVAL_DOCUMENT."""
    if config.USE_VERTEX:
        return _vertex_embeddings()

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=config.GEMINI_EMBED_MODEL,
        task_type=config.EMBED_TASK_DOCUMENT,
        output_dimensionality=config.EMBED_DIM,
    )


def query_embeddings():
    """Embeddings for user queries — task type RETRIEVAL_QUERY."""
    if config.USE_VERTEX:
        return _vertex_embeddings()

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=config.GEMINI_EMBED_MODEL,
        task_type=config.EMBED_TASK_QUERY,
        output_dimensionality=config.EMBED_DIM,
    )
