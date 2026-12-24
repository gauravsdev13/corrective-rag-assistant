from __future__ import annotations

from typing import Literal
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.graph.nodes import CRAGNodes, LLMProtocol
from app.graph.state import CRAGState
from app.retrieval.vector_store import HybridVectorStore


def build_crag_graph(
    vector_store: HybridVectorStore,
    llm: LLMProtocol,
    settings: Settings,
):
    """Compile the LangGraph Corrective RAG workflow."""
    nodes = CRAGNodes(vector_store=vector_store, llm=llm, settings=settings)

    def decide_after_grading(
        state: CRAGState,
    ) -> Literal["generate_answer", "rewrite_query", "fallback_no_answer"]:
        if state["graded_documents"]:
            return "generate_answer"
        if state["loop_count"] < settings.max_crag_loops:
            return "rewrite_query"
        return "fallback_no_answer"

    workflow = StateGraph(CRAGState)
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("grade_documents", nodes.grade_documents)
    workflow.add_node("rewrite_query", nodes.rewrite_query)
    workflow.add_node("generate_answer", nodes.generate_answer)
    workflow.add_node("fallback_no_answer", nodes.fallback_no_answer)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "fallback_no_answer": "fallback_no_answer",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("fallback_no_answer", END)

    return workflow.compile()


def initial_crag_state(
    question: str,
    use_hybrid: bool = True,
    use_reranker: bool = True,
) -> CRAGState:
    """Create initial state for a Corrective RAG run."""
    return {
        "question": question,
        "current_query": question,
        "use_hybrid": use_hybrid,
        "use_reranker": use_reranker,
        "documents": [],
        "graded_documents": [],
        "rewritten_queries": [],
        "steps": [],
        "loop_count": 0,
        "generation": "",
        "citations": [],
        "grounded": False,
    }
