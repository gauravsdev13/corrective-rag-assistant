from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Represents an indexed chunk of a document with citation metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int = 1
    section: str = "General"
    content: str
    score: float = 0.0


class Citation(BaseModel):
    """Structured citation returned alongside generated answers."""

    index: int
    doc_id: str
    filename: str
    page: int
    section: str
    snippet: str
    score: float


class ChatRequest(BaseModel):
    """User query payload for the Corrective RAG chat endpoint."""

    question: str = Field(..., min_length=1, max_length=2000)
    use_hybrid: bool = True
    use_reranker: bool = True


class ChatResponse(BaseModel):
    """Non-streaming response payload from Corrective RAG."""

    answer: str
    citations: list[Citation]
    steps: list[str]
    rewritten_queries: list[str]
    grounded: bool


class DocumentInfo(BaseModel):
    """Summary metadata for an indexed document."""

    doc_id: str
    filename: str
    chunk_count: int


class IngestResponse(BaseModel):
    """Response after ingesting a document."""

    doc_id: str
    filename: str
    chunks_indexed: int
    message: str
