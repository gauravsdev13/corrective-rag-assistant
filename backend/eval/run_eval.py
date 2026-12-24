"""RAGAS Evaluation Script: Baseline Dense RAG vs Hybrid + Reranked Corrective RAG.

Usage:
    python -m eval.run_eval
"""
from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from app.config import get_settings
from app.graph.workflow import build_crag_graph, initial_crag_state
from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import parse_document
from app.retrieval.vector_store import HybridVectorStore


def run_benchmark() -> None:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("Set GEMINI_API_KEY in .env before running RAGAS evaluation.")

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.0,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model=f"models/{settings.gemini_embedding_model}",
        google_api_key=settings.gemini_api_key,
    )

    # Use an isolated in-memory Qdrant instance for reproducible benchmarking
    vector_store = HybridVectorStore(
        settings=settings,
        client=QdrantClient(":memory:"),
        embedder=embeddings,
    )

    sample_doc = Path(__file__).resolve().parent.parent / "sample_docs" / "architecture_guide.md"
    pages = parse_document(sample_doc.name, sample_doc.read_bytes())
    chunks = chunk_pages(doc_id="eval-doc", filename=sample_doc.name, pages=pages)
    vector_store.upsert_chunks(chunks)

    dataset_path = Path(__file__).resolve().parent / "dataset.json"
    eval_items = json.loads(dataset_path.read_text(encoding="utf-8"))

    graph = build_crag_graph(vector_store=vector_store, llm=llm, settings=settings)

    for label, use_hybrid, use_reranker in [
        ("Baseline (Dense Only)", False, False),
        ("CRAG (Hybrid + Rerank)", True, True),
    ]:
        rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
        for item in eval_items:
            state = initial_crag_state(
                question=item["question"],
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
            )
            result = graph.invoke(state)
            contexts = [c.snippet for c in result["citations"]] or ["No context retrieved."]
            rows["question"].append(item["question"])
            rows["answer"].append(result["generation"])
            rows["contexts"].append(contexts)
            rows["ground_truth"].append(item["ground_truth"])

        hf_dataset = Dataset.from_dict(rows)
        scores = evaluate(
            dataset=hf_dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=llm,
            embeddings=embeddings,
        )
        print(f"\n=== {label} ===")
        print(scores)


if __name__ == "__main__":
    run_benchmark()
