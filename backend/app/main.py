from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.graph.workflow import build_crag_graph, initial_crag_state
from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import parse_document
from app.models.schemas import ChatRequest, ChatResponse, DocumentInfo, IngestResponse
from app.observability.tracing import get_langfuse_handler
from app.retrieval.vector_store import HybridVectorStore


class AppContainer:
    """Holds initialized runtime services."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.vector_store = HybridVectorStore(settings=settings)
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            if not self.settings.gemini_api_key:
                raise HTTPException(
                    status_code=500,
                    detail="GEMINI_API_KEY is not set. Add it to your .env file.",
                )
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._llm = ChatGoogleGenerativeAI(
                model=self.settings.gemini_llm_model,
                google_api_key=self.settings.gemini_api_key,
                temperature=0.1,
            )
        return self._llm


container: AppContainer | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global container
    settings = get_settings()
    container = AppContainer(settings=settings)
    yield


app = FastAPI(
    title="Corrective RAG Assistant API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_container() -> AppContainer:
    if container is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return container


@app.get("/health")
def health_check() -> dict:
    c = _get_container()
    return {
        "status": "ok",
        "gemini_configured": bool(c.settings.gemini_api_key),
        "documents_indexed": len(c.vector_store.list_documents()),
    }


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    return _get_container().vector_store.list_documents()


@app.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    c = _get_container()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    raw_bytes = await file.read()
    try:
        pages = parse_document(file.filename, raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not pages:
        raise HTTPException(status_code=400, detail="No readable text found in document")

    doc_id = str(uuid.uuid4())
    chunks = chunk_pages(doc_id=doc_id, filename=file.filename, pages=pages)
    try:
        indexed = c.vector_store.upsert_chunks(chunks)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunks_indexed=indexed,
        message=f"Successfully indexed {indexed} chunks from {file.filename}.",
    )


@app.post("/documents/sample", response_model=IngestResponse)
def load_sample_document() -> IngestResponse:
    c = _get_container()
    sample_path = Path(__file__).resolve().parent.parent / "sample_docs" / "architecture_guide.md"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample document not found")

    raw_bytes = sample_path.read_bytes()
    pages = parse_document(sample_path.name, raw_bytes)
    doc_id = "sample-architecture-guide"
    c.vector_store.delete_document(doc_id)
    chunks = chunk_pages(doc_id=doc_id, filename=sample_path.name, pages=pages)
    try:
        indexed = c.vector_store.upsert_chunks(chunks)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        doc_id=doc_id,
        filename=sample_path.name,
        chunks_indexed=indexed,
        message=f"Loaded sample document ({indexed} chunks).",
    )


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    _get_container().vector_store.delete_document(doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    c = _get_container()
    graph = build_crag_graph(c.vector_store, c.llm, c.settings)
    state = initial_crag_state(
        question=request.question,
        use_hybrid=request.use_hybrid,
        use_reranker=request.use_reranker,
    )
    langfuse_handler = get_langfuse_handler(c.settings)
    config = {"callbacks": [langfuse_handler]} if langfuse_handler else {}
    final_state = graph.invoke(state, config=config)

    return ChatResponse(
        answer=final_state["generation"],
        citations=final_state["citations"],
        steps=final_state["steps"],
        rewritten_queries=final_state["rewritten_queries"],
        grounded=final_state["grounded"],
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    c = _get_container()
    graph = build_crag_graph(c.vector_store, c.llm, c.settings)
    state = initial_crag_state(
        question=request.question,
        use_hybrid=request.use_hybrid,
        use_reranker=request.use_reranker,
    )
    langfuse_handler = get_langfuse_handler(c.settings)
    config = {"callbacks": [langfuse_handler]} if langfuse_handler else {}

    async def event_generator() -> AsyncGenerator[str, None]:
        latest_state = dict(state)
        for event in graph.stream(state, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                latest_state.update(node_output)
                step_msg = (node_output.get("steps") or [""])[-1]
                payload = json.dumps(
                    {"type": "step", "node": node_name, "message": step_msg}
                )
                yield f"data: {payload}\n\n"

        result_payload = json.dumps(
            {
                "type": "result",
                "data": {
                    "answer": latest_state.get("generation", ""),
                    "citations": [
                        cit.model_dump() for cit in latest_state.get("citations", [])
                    ],
                    "steps": latest_state.get("steps", []),
                    "rewritten_queries": latest_state.get("rewritten_queries", []),
                    "grounded": latest_state.get("grounded", False),
                },
            }
        )
        yield f"data: {result_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
