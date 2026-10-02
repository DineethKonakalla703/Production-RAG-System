"""Retrieval service for querying ChromaDB vector store."""

import logging
import time
from typing import List, Tuple
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import RetrievedChunk
from app.services.vector_store import get_vector_store_manager
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.retrieval")


def retrieve_relevant_chunks(
    question: str,
    top_k: int = None,
    score_threshold: float = None,
) -> Tuple[List[RetrievedChunk], float]:
    """Retrieve top-k relevant chunks exceeding the similarity score threshold.

    Returns:
        Tuple of (list of RetrievedChunk objects, retrieval duration in ms)
    """
    settings = get_settings()
    k = top_k if top_k is not None else settings.TOP_K
    threshold = (
        score_threshold
        if score_threshold is not None
        else settings.SIMILARITY_SCORE_THRESHOLD
    )

    t0 = time.perf_counter()
    with trace_span("retrieval.query", {"question": question[:100], "top_k": k, "threshold": threshold}):
        store = get_vector_store_manager()
        raw_results: List[Tuple[Document, float]] = store.similarity_search_with_score(
            query=question,
            top_k=k,
        )

        retrieved_chunks: List[RetrievedChunk] = []
        for doc, score in raw_results:
            if score >= threshold:
                retrieved_chunks.append(
                    RetrievedChunk(
                        chunk_id=doc.metadata.get("chunk_id", "unknown"),
                        document_id=doc.metadata.get("document_id", "unknown"),
                        filename=doc.metadata.get("filename", "unknown"),
                        chunk_index=int(doc.metadata.get("chunk_index", 0)),
                        content=doc.page_content,
                        score=round(score, 4),
                    )
                )

        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            f"Retrieved {len(retrieved_chunks)}/{len(raw_results)} chunks above threshold {threshold} "
            f"in {retrieval_ms:.2f}ms"
        )
        return retrieved_chunks, round(retrieval_ms, 2)
