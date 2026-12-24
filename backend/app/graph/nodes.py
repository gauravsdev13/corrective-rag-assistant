from __future__ import annotations

import json
import re
from typing import Protocol

from app.config import Settings
from app.graph.state import CRAGState
from app.models.schemas import Citation, DocumentChunk
from app.retrieval.reranker import rerank_chunks
from app.retrieval.vector_store import HybridVectorStore


class LLMProtocol(Protocol):
    def invoke(self, prompt: str) -> object: ...


class CRAGNodes:
    """Node implementations for the Corrective RAG LangGraph workflow."""

    def __init__(
        self,
        vector_store: HybridVectorStore,
        llm: LLMProtocol,
        settings: Settings,
    ) -> None:
        self.vector_store = vector_store
        self.llm = llm
        self.settings = settings

    def retrieve(self, state: CRAGState) -> dict:
        query = state["current_query"]
        raw_docs = self.vector_store.search(
            query=query,
            top_k=15,
            use_hybrid=state["use_hybrid"],
        )

        if state["use_reranker"] and raw_docs:
            docs = rerank_chunks(
                query=query,
                chunks=raw_docs,
                top_k=self.settings.top_k_rerank,
                llm=self.llm,
            )
            mode = "Hybrid + Rerank" if state["use_hybrid"] else "Dense + Rerank"
        else:
            docs = raw_docs[: self.settings.top_k_rerank]
            mode = "Hybrid" if state["use_hybrid"] else "Dense"

        steps = [*state["steps"], f"Retrieved {len(docs)} chunks ({mode}) for: '{query}'"]
        return {"documents": docs, "steps": steps}

    def grade_documents(self, state: CRAGState) -> dict:
        docs = state["documents"]
        question = state["question"]
        if not docs:
            steps = [*state["steps"], "Grader: 0 chunks available to grade."]
            return {"graded_documents": [], "steps": steps}

        numbered = "\n\n".join(
            f"[{i}] {doc.content[:600]}" for i, doc in enumerate(docs)
        )
        prompt = (
            "You are a strict relevance grader. Given the user's question and candidate chunks, "
            "determine which chunks contain information useful for answering the question.\n"
            f"Question: {question}\n\n"
            f"Chunks:\n{numbered}\n\n"
            "Return ONLY a JSON object like {\"relevant_indices\": [0, 2]} listing the indices of relevant chunks. "
            "If none are relevant, return {\"relevant_indices\": []}."
        )
        raw = self.llm.invoke(prompt)
        content = getattr(raw, "content", str(raw))
        relevant_indices = _parse_relevant_indices(content, len(docs))
        graded = [docs[i] for i in relevant_indices]

        steps = [
            *state["steps"],
            f"Grader kept {len(graded)}/{len(docs)} relevant chunks.",
        ]
        return {"graded_documents": graded, "steps": steps}

    def rewrite_query(self, state: CRAGState) -> dict:
        question = state["question"]
        previous = state["current_query"]
        prompt = (
            "Rewrite the search query to improve document retrieval recall. "
            "Use technical synonyms or expand acronyms without changing the core intent.\n"
            f"Original question: {question}\n"
            f"Previous query: {previous}\n"
            "Return ONLY the rewritten search query text, nothing else."
        )
        raw = self.llm.invoke(prompt)
        rewritten = getattr(raw, "content", str(raw)).strip().strip('"').strip("'")
        if not rewritten:
            rewritten = question

        loop_count = state["loop_count"] + 1
        rewritten_queries = [*state["rewritten_queries"], rewritten]
        steps = [*state["steps"], f"Query rewritten (attempt {loop_count}): '{rewritten}'"]
        return {
            "current_query": rewritten,
            "loop_count": loop_count,
            "rewritten_queries": rewritten_queries,
            "steps": steps,
        }

    def generate_answer(self, state: CRAGState) -> dict:
        graded_docs = state["graded_documents"]
        question = state["question"]

        context_blocks = "\n\n".join(
            f"[{i}] (File: {doc.filename}, Page: {doc.page}, Section: {doc.section})\n{doc.content}"
            for i, doc in enumerate(graded_docs, start=1)
        )
        prompt = (
            "You are a precise technical assistant. Answer the user's question using ONLY the provided context.\n"
            "Rules:\n"
            "1. Cite sources inline using [1], [2], etc. matching the numbered context blocks.\n"
            "2. Do not invent facts outside the context.\n"
            "3. Keep the answer clear, structured, and concise.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context_blocks}"
        )
        raw = self.llm.invoke(prompt)
        answer = getattr(raw, "content", str(raw)).strip()

        citations = [
            Citation(
                index=i,
                doc_id=doc.doc_id,
                filename=doc.filename,
                page=doc.page,
                section=doc.section,
                snippet=doc.content[:320],
                score=doc.score,
            )
            for i, doc in enumerate(graded_docs, start=1)
        ]
        steps = [*state["steps"], f"Generated grounded answer with {len(citations)} citations."]
        return {
            "generation": answer,
            "citations": citations,
            "grounded": True,
            "steps": steps,
        }

    def fallback_no_answer(self, state: CRAGState) -> dict:
        answer = (
            "I could not find sufficiently relevant information in the indexed documents "
            "to answer this question reliably. Try uploading relevant documentation or "
            "rephrasing your question."
        )
        steps = [*state["steps"], "Fallback triggered: no relevant context after retries."]
        return {
            "generation": answer,
            "citations": [],
            "grounded": False,
            "steps": steps,
        }


def _parse_relevant_indices(text: str, max_len: int) -> list[int]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        indices = data.get("relevant_indices", [])
        return [int(i) for i in indices if isinstance(i, int) and 0 <= i < max_len]
    except Exception:
        return []
