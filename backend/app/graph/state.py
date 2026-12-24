from __future__ import annotations

from typing import TypedDict
from app.models.schemas import Citation, DocumentChunk


class CRAGState(TypedDict):
    """State passed between LangGraph Corrective RAG nodes."""

    question: str
    current_query: str
    use_hybrid: bool
    use_reranker: bool
    documents: list[DocumentChunk]
    graded_documents: list[DocumentChunk]
    rewritten_queries: list[str]
    steps: list[str]
    loop_count: int
    generation: str
    citations: list[Citation]
    grounded: bool
