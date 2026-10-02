"""Retrieval service supporting Dense, BM25 Hybrid Fusion, and Cross-Encoder Re-ranking."""

import time
import logging
from typing import List, Tuple, Optional
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import RetrievedChunk
from app.services.vector_store import get_vector_store_manager
from app.services.hybrid_retrieval import hybrid_search
from app.services.reranker import get_reranker
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.retrieval")


def retrieve_relevant_chunks(
    question: str,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
    use_hybrid: bool = True,
    use_reranker: bool = True,
) -> Tuple[List[RetrievedChunk], float]:
    """Retrieve relevant chunks using dense/hybrid search and cross-encoder re-ranking.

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
    with trace_span(
        "retrieval.pipeline",
        {"question": question[:100], "top_k": k, "hybrid": use_hybrid, "rerank": use_reranker},
    ):
        raw_candidates: List[RetrievedChunk] = []

        if use_hybrid:
            # Multi-stage Stage 1: Hybrid BM25 + Dense RRF Search
            hybrid_results = hybrid_search(query=question, top_k=max(k * 2, 8))
            for item in hybrid_results:
                doc = item["document"]
                raw_candidates.append(
                    RetrievedChunk(
                        chunk_id=doc.metadata.get("chunk_id", "unknown"),
                        document_id=doc.metadata.get("document_id", "unknown"),
                        filename=doc.metadata.get("filename", "unknown"),
                        chunk_index=int(doc.metadata.get("chunk_index", 0)),
                        content=doc.page_content,
                        score=item["normalized_rrf_score"],
                    )
                )

        if not raw_candidates:
            # Fallback / Pure Dense Search
            store = get_vector_store_manager()
            dense_results = store.similarity_search_with_score(query=question, top_k=max(k * 2, 8))
            for doc, score in dense_results:
                raw_candidates.append(
                    RetrievedChunk(
                        chunk_id=doc.metadata.get("chunk_id", "unknown"),
                        document_id=doc.metadata.get("document_id", "unknown"),
                        filename=doc.metadata.get("filename", "unknown"),
                        chunk_index=int(doc.metadata.get("chunk_index", 0)),
                        content=doc.page_content,
                        score=round(score, 4),
                    )
                )

        # Multi-stage Stage 2: Cross-Encoder Re-ranking
        if use_reranker and raw_candidates:
            reranker = get_reranker()
            reranked_chunks = reranker.rerank(query=question, candidates=raw_candidates, top_k=k)
        else:
            raw_candidates.sort(key=lambda x: x.score, reverse=True)
            reranked_chunks = raw_candidates[:k]

        # Stage 3: Score threshold filtering
        final_chunks = [c for c in reranked_chunks if c.score >= threshold]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            f"Retrieval complete: {len(final_chunks)}/{len(raw_candidates)} chunks passed threshold {threshold} "
            f"in {elapsed_ms:.2f}ms"
        )
        return final_chunks, round(elapsed_ms, 2)
