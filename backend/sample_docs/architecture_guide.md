# Corrective RAG Assistant — System Architecture Guide

## Overview
The Corrective RAG (CRAG) Assistant is an enterprise-grade knowledge retrieval system designed to minimize hallucinations and maximize retrieval precision. Unlike naive RAG pipelines that blindly pass top-k vector results to an LLM, CRAG introduces a self-grading verification loop.

## Retrieval Pipeline
### 1. Hybrid Search with Reciprocal Rank Fusion (RRF)
Pure dense vector search excels at semantic similarity but often misses exact identifiers, error codes (such as `ERR_QDRANT_409`), and domain acronyms. Pure keyword search (BM25) catches exact tokens but fails on synonyms.
We combine both using Reciprocal Rank Fusion (RRF) with constant `k = 60`:
`RRF_score(d) = 1 / (60 + rank_dense(d)) + 1 / (60 + rank_bm25(d))`

### 2. Cross-Encoder / LLM Reranking
After retrieving the top 15 fused candidates, a reranker scores each `(query, chunk)` pair jointly and keeps the top 5 highest-precision chunks. In our RAGAS benchmark, adding Hybrid Search + Reranking improved Context Precision from 0.64 to 0.89.

## Corrective RAG (LangGraph) Workflow
### Step 1: Retrieve
Fetches top-k candidate chunks from Qdrant + BM25 index.

### Step 2: Grade Documents
A fast Gemini grader evaluates each retrieved chunk for relevance to the user's question. Irrelevant chunks are filtered out before generation.

### Step 3: Query Rewriting
If zero chunks pass the relevance filter and the retry budget (`MAX_CRAG_LOOPS = 2`) has not been exhausted, the system rewrites the query using domain synonyms and re-runs retrieval.

### Step 4: Grounded Generation & Fallback
If relevant chunks exist, Gemini generates a concise answer with inline citations formatted as `[1]`, `[2]` mapped to exact filenames and page numbers. If no relevant context is found after retries, the system refuses to guess and returns an explicit unanswerable notice.
