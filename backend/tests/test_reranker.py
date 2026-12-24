from app.models.schemas import DocumentChunk
from app.retrieval.reranker import rerank_chunks
from app.retrieval.vector_store import reciprocal_rank_fusion


def _make_chunk(cid: str, content: str, score: float = 0.0) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id="d1",
        filename="test.md",
        page=1,
        section="Test",
        content=content,
        score=score,
    )


def test_reciprocal_rank_fusion_boosts_shared_hits():
    c1 = _make_chunk("1", "Qdrant hybrid search uses RRF")
    c2 = _make_chunk("2", "FastAPI handles streaming")
    c3 = _make_chunk("3", "Docker Compose runs services")

    fused = reciprocal_rank_fusion(
        dense_results=[c2, c1],
        sparse_results=[c1, c3],
        top_k=3,
    )
    # Chunk "1" appears in both lists, so it should rank first
    assert fused[0].chunk_id == "1"


def test_lexical_reranker_prioritizes_query_matches():
    c1 = _make_chunk("1", "Unrelated baking recipe with sugar", score=0.5)
    c2 = _make_chunk("2", "Corrective RAG uses LangGraph query rewriting", score=0.2)

    reranked = rerank_chunks("LangGraph Corrective RAG", [c1, c2], top_k=2, llm=None)
    assert reranked[0].chunk_id == "2"
