from types import SimpleNamespace
from qdrant_client import QdrantClient

from app.config import Settings
from app.graph.workflow import build_crag_graph, initial_crag_state
from app.models.schemas import DocumentChunk
from app.retrieval.vector_store import HybridVectorStore


class FakeEmbedder:
    """Deterministic bag-of-characters embedder for offline unit tests."""

    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            float(lower.count("rag")),
            float(lower.count("qdrant")),
            float(lower.count("error")),
            1.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FakeLLM:
    """Simulates grader rejection on first pass, rewrite, then grounded answer."""

    def __init__(self, always_reject: bool = False) -> None:
        self.always_reject = always_reject
        self.grade_calls = 0

    def invoke(self, prompt: str):
        if "precision search reranker" in prompt:
            return SimpleNamespace(content='[{"index": 0, "score": 0.95}]')
        if "strict relevance grader" in prompt:
            self.grade_calls += 1
            if self.always_reject or self.grade_calls == 1:
                return SimpleNamespace(content='{"relevant_indices": []}')
            return SimpleNamespace(content='{"relevant_indices": [0]}')
        if "Rewrite the search query" in prompt:
            return SimpleNamespace(content="Qdrant hybrid RAG error")
        return SimpleNamespace(content="Qdrant uses hybrid search with RRF [1].")


def _build_test_store() -> HybridVectorStore:
    settings = Settings(gemini_api_key="test-key", max_crag_loops=1)
    store = HybridVectorStore(
        settings=settings,
        client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
    )
    store.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="00000000-0000-0000-0000-000000000001",
                doc_id="doc-1",
                filename="guide.md",
                page=1,
                section="Hybrid",
                content="Qdrant hybrid search combines BM25 and dense vectors.",
            )
        ]
    )
    return store


def test_crag_rewrites_query_and_answers_with_citations():
    settings = Settings(gemini_api_key="test-key", max_crag_loops=1)
    store = _build_test_store()
    graph = build_crag_graph(store, FakeLLM(always_reject=False), settings)

    result = graph.invoke(initial_crag_state("How does search work?"))

    assert result["grounded"] is True
    assert len(result["rewritten_queries"]) == 1
    assert len(result["citations"]) == 1
    assert "[1]" in result["generation"]


def test_crag_triggers_fallback_when_no_relevant_docs():
    settings = Settings(gemini_api_key="test-key", max_crag_loops=1)
    store = _build_test_store()
    graph = build_crag_graph(store, FakeLLM(always_reject=True), settings)

    result = graph.invoke(initial_crag_state("What is the weather in Mars?"))

    assert result["grounded"] is False
    assert result["citations"] == []
    assert "could not find sufficiently relevant information" in result["generation"].lower()
