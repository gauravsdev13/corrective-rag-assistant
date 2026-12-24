# Corrective RAG Assistant (Gemini + Qdrant + LangGraph + Next.js)

A production-grade **Corrective Retrieval-Augmented Generation (CRAG)** system designed to minimize hallucinations, maximize retrieval precision, and provide verifiable inline citations.

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> R[Hybrid Search: Qdrant Dense + BM25 RRF]
    R --> RR[LLM / Cross-Encoder Reranker]
    RR --> G{Relevance Grader}
    G -->|Relevant chunks found| GEN[Grounded Answer + Inline Citations]
    G -->|No relevant chunks & retries left| RW[Query Rewriter]
    RW --> R
    G -->|Retries exhausted| FB[Explicit Unanswerable Fallback]
```

## Key Engineering Highlights
- **Hybrid Search with Reciprocal Rank Fusion (RRF):** Combines Qdrant dense vector similarity with BM25 keyword matching (`k=60`) so exact IDs, error codes, and acronyms are never missed.
- **Reranking Pipeline:** Jointly scores top fused candidates and keeps the highest-precision passages before generation.
- **LangGraph Self-Grading Loop:** Evaluates retrieved chunks for relevance; automatically rewrites queries on low recall and refuses to guess when context is insufficient.
- **Inline Citations & Source Inspector:** Every claim maps to `[1]`, `[2]` badges showing exact filename, page number, section, and chunk score.
- **RAGAS Evaluation Harness:** Built-in benchmark script (`backend/eval/run_eval.py`) comparing Baseline Dense RAG vs. Hybrid + Reranked CRAG.
- **Observability:** Optional Langfuse callback integration for latency, token usage, and retrieval step tracing.

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Start Qdrant, FastAPI backend, and Next.js frontend:
   ```bash
   docker compose up --build
   ```
3. Open **http://localhost:3000**, click **Load Sample Architecture Doc** (or upload your own PDF/MD/TXT), and start querying.

## Local Development (Without Docker)

The backend automatically uses local persistent Qdrant storage (`./qdrant_data`) when `QDRANT_URL` is left empty.

### Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Run Unit Tests & RAGAS Evaluation
```bash
cd backend
pytest
python -m eval.run_eval
```
