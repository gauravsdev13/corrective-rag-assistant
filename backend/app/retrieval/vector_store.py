from __future__ import annotations

import logging
import re
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.models.schemas import DocumentChunk, DocumentInfo

logger = logging.getLogger(__name__)


class EmbedderProtocol(Protocol):
    """Minimal embedding interface for production and test injection."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class HybridVectorStore:
    """Manages Qdrant dense vectors and an in-memory BM25 index with RRF fusion."""

    def __init__(
        self,
        settings: Settings,
        client: QdrantClient | None = None,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.settings = settings
        self.collection_name = settings.qdrant_collection

        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url)
        else:
            self.client = QdrantClient(path=settings.qdrant_path)

        self._embedder = embedder
        self._bm25_chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None
        self._sync_bm25_from_qdrant()

    @property
    def embedder(self) -> EmbedderProtocol:
        if self._embedder is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._embedder = GoogleGenerativeAIEmbeddings(
                model=f"models/{self.settings.gemini_embedding_model}",
                google_api_key=self.settings.gemini_api_key,
            )
        return self._embedder

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def _sync_bm25_from_qdrant(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self._bm25_chunks = []
            self._bm25 = None
            return

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=10000,
            with_payload=True,
            with_vectors=False,
        )
        chunks = [
            DocumentChunk(
                chunk_id=str(pt.id),
                doc_id=pt.payload["doc_id"],
                filename=pt.payload["filename"],
                page=int(pt.payload.get("page", 1)),
                section=pt.payload.get("section", "General"),
                content=pt.payload["content"],
            )
            for pt in points
            if pt.payload
        ]
        self._rebuild_bm25(chunks)

    def _rebuild_bm25(self, chunks: list[DocumentChunk]) -> None:
        self._bm25_chunks = chunks
        if chunks:
            tokenized = [_tokenize(c.content) for c in chunks]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed and store chunks in Qdrant, then refresh the BM25 index."""
        if not chunks:
            return 0

        vectors = self.embedder.embed_documents([c.content for c in chunks])
        self._ensure_collection(len(vectors[0]))

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "page": chunk.page,
                    "section": chunk.section,
                    "content": chunk.content,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        self._sync_bm25_from_qdrant()
        return len(points)

    def list_documents(self) -> list[DocumentInfo]:
        """Return unique indexed documents with their chunk counts."""
        grouped: dict[str, DocumentInfo] = {}
        for chunk in self._bm25_chunks:
            if chunk.doc_id not in grouped:
                grouped[chunk.doc_id] = DocumentInfo(
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    chunk_count=0,
                )
            grouped[chunk.doc_id].chunk_count += 1
        return list(grouped.values())

    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks belonging to a document ID."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )
        self._sync_bm25_from_qdrant()

    def search(
        self,
        query: str,
        top_k: int = 10,
        use_hybrid: bool = True,
    ) -> list[DocumentChunk]:
        """Run dense search or Hybrid (Dense + BM25) with Reciprocal Rank Fusion."""
        if not self.client.collection_exists(self.collection_name) or not self._bm25_chunks:
            return []

        query_vec = self.embedder.embed_query(query)
        dense_hits = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=self.settings.top_k_dense,
            with_payload=True,
        ).points

        dense_chunks = [
            DocumentChunk(
                chunk_id=str(hit.id),
                doc_id=hit.payload["doc_id"],
                filename=hit.payload["filename"],
                page=int(hit.payload.get("page", 1)),
                section=hit.payload.get("section", "General"),
                content=hit.payload["content"],
                score=float(hit.score),
            )
            for hit in dense_hits
            if hit.payload
        ]

        if not use_hybrid or self._bm25 is None:
            return dense_chunks[:top_k]

        bm25_scores = self._bm25.get_scores(_tokenize(query))
        bm25_ranked_indices = sorted(
            range(len(self._bm25_chunks)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[: self.settings.top_k_bm25]
        bm25_chunks = [
            self._bm25_chunks[i] for i in bm25_ranked_indices if bm25_scores[i] > 0
        ]

        return reciprocal_rank_fusion(dense_chunks, bm25_chunks, top_k=top_k)


def reciprocal_rank_fusion(
    dense_results: list[DocumentChunk],
    sparse_results: list[DocumentChunk],
    k: int = 60,
    top_k: int = 10,
) -> list[DocumentChunk]:
    """Combine dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    by_id: dict[str, DocumentChunk] = {}

    for rank, chunk in enumerate(dense_results, start=1):
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        by_id[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(sparse_results, start=1):
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        by_id.setdefault(chunk.chunk_id, chunk)

    ordered_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    fused: list[DocumentChunk] = []
    for cid in ordered_ids:
        item = by_id[cid].model_copy(update={"score": round(scores[cid], 6)})
        fused.append(item)
    return fused
