from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from app.models.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class LLMProtocol(Protocol):
    """Minimal LLM protocol for reranking and tests."""

    def invoke(self, prompt: str) -> object: ...


def rerank_chunks(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 5,
    llm: LLMProtocol | None = None,
) -> list[DocumentChunk]:
    """Rerank candidate chunks using Gemini listwise scoring with lexical fallback."""
    if not chunks:
        return []
    if len(chunks) <= 1:
        return chunks[:top_k]

    if llm is not None:
        try:
            return _llm_rerank(query, chunks, top_k, llm)
        except Exception as exc:
            logger.warning("LLM reranker failed, falling back to lexical overlap: %s", exc)

    return _lexical_rerank(query, chunks, top_k)


def _llm_rerank(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int,
    llm: LLMProtocol,
) -> list[DocumentChunk]:
    numbered = "\n\n".join(
        f"[{i}] ({c.filename}, p.{c.page}): {c.content[:500]}"
        for i, c in enumerate(chunks)
    )
    prompt = (
        "You are a precision search reranker. Score each candidate passage from 0.0 to 1.0 "
        "based on how directly it helps answer the user query.\n"
        f"Query: {query}\n\n"
        f"Candidates:\n{numbered}\n\n"
        "Return ONLY a JSON array of objects with keys 'index' (int) and 'score' (float), "
        "sorted descending by score."
    )
    raw = llm.invoke(prompt)
    content = getattr(raw, "content", str(raw))
    match = re.search(r"\[.*\]", content, re.DOTALL)
    if not match:
        return _lexical_rerank(query, chunks, top_k)

    parsed = json.loads(match.group(0))
    reranked: list[DocumentChunk] = []
    seen: set[int] = set()
    for item in parsed:
        idx = int(item["index"])
        score = float(item["score"])
        if 0 <= idx < len(chunks) and idx not in seen:
            seen.add(idx)
            reranked.append(chunks[idx].model_copy(update={"score": round(score, 4)}))

    # Append any omitted candidates at the end in original order
    for idx, chunk in enumerate(chunks):
        if idx not in seen:
            reranked.append(chunk)

    return reranked[:top_k]


def _lexical_rerank(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int,
) -> list[DocumentChunk]:
    """Deterministic keyword-overlap + RRF blend used as a fast fallback."""
    query_terms = set(re.findall(r"[a-zA-Z0-9_]+", query.lower()))
    if not query_terms:
        return chunks[:top_k]

    scored: list[DocumentChunk] = []
    for chunk in chunks:
        doc_terms = set(re.findall(r"[a-zA-Z0-9_]+", chunk.content.lower()))
        overlap = len(query_terms & doc_terms) / len(query_terms)
        blended = 0.6 * overlap + 0.4 * min(chunk.score * 20, 1.0)
        scored.append(chunk.model_copy(update={"score": round(blended, 4)}))

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:top_k]
