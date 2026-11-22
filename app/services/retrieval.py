"""Retrieval service supporting Dense, BM25 Hybrid Fusion, and Cross-Encoder Re-ranking."""

import time
import logging
from typing import List, Tuple, Optional, Dict, Any
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import (
    RetrievedChunk,
    RetrievalStrategyResult,
    RetrievalComparisonResponse,
)
from app.services.vector_store import get_vector_store_manager
from app.services.hybrid_retrieval import hybrid_search, get_bm25_manager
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


def compare_retrieval_strategies(
    query: str,
    top_k: int = 4,
) -> RetrievalComparisonResponse:
    """Execute all 4 retrieval strategies side-by-side for a single query.

    Strategies evaluated:
    1. BM25 Lexical Retrieval (Okapi BM25 on tokenized corpus)
    2. Dense Vector Retrieval (Cosine similarity in ChromaDB)
    3. Hybrid Retrieval (BM25 + Dense RRF fusion, k=60)
    4. Full Pipeline (Hybrid RRF + Cross-Encoder neural reranker)
    """
    settings = get_settings()
    k = top_k if top_k is not None else settings.TOP_K

    # 1. BM25 Lexical Search alone
    t0 = time.perf_counter()
    bm25_mgr = get_bm25_manager()
    bm25_raw = bm25_mgr.search(query=query, top_k=k)
    bm25_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    bm25_chunks: List[RetrievedChunk] = []
    for doc, score in bm25_raw:
        bm25_chunks.append(
            RetrievedChunk(
                chunk_id=doc.metadata.get("chunk_id", "unknown"),
                document_id=doc.metadata.get("document_id", "unknown"),
                filename=doc.metadata.get("filename", "unknown"),
                chunk_index=int(doc.metadata.get("chunk_index", 0)),
                content=doc.page_content,
                score=round(float(score), 4),
            )
        )

    # 2. Dense Vector Search alone
    t0 = time.perf_counter()
    store = get_vector_store_manager()
    dense_raw = store.similarity_search_with_score(query=query, top_k=k)
    dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    dense_chunks: List[RetrievedChunk] = []
    for doc, score in dense_raw:
        dense_chunks.append(
            RetrievedChunk(
                chunk_id=doc.metadata.get("chunk_id", "unknown"),
                document_id=doc.metadata.get("document_id", "unknown"),
                filename=doc.metadata.get("filename", "unknown"),
                chunk_index=int(doc.metadata.get("chunk_index", 0)),
                content=doc.page_content,
                score=round(float(score), 4),
            )
        )

    # 3. Hybrid RRF Search alone (no cross-encoder)
    t0 = time.perf_counter()
    hybrid_raw = hybrid_search(query=query, top_k=k)
    hybrid_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    hybrid_chunks: List[RetrievedChunk] = []
    for item in hybrid_raw:
        doc = item["document"]
        hybrid_chunks.append(
            RetrievedChunk(
                chunk_id=doc.metadata.get("chunk_id", "unknown"),
                document_id=doc.metadata.get("document_id", "unknown"),
                filename=doc.metadata.get("filename", "unknown"),
                chunk_index=int(doc.metadata.get("chunk_index", 0)),
                content=doc.page_content,
                score=round(float(item["normalized_rrf_score"]), 4),
            )
        )

    # 4. Full Pipeline (Hybrid + Cross-Encoder Reranking)
    t0 = time.perf_counter()
    reranked_chunks, _ = retrieve_relevant_chunks(
        question=query,
        top_k=k,
        score_threshold=0.0,  # return all top_k for comparison
        use_hybrid=True,
        use_reranker=True,
    )
    reranked_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Rank Shift Analysis (comparing Hybrid rank vs Reranked rank)
    hybrid_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(hybrid_chunks)}
    rank_shifts = []
    for new_rank, c in enumerate(reranked_chunks, 1):
        prev_rank = hybrid_rank_map.get(c.chunk_id)
        rank_shifts.append({
            "chunk_id": c.chunk_id,
            "filename": c.filename,
            "chunk_index": c.chunk_index,
            "hybrid_rank": prev_rank,
            "reranked_rank": new_rank,
            "shift": (prev_rank - new_rank) if prev_rank else "new_entry",
        })

    # Summary statistics
    bm25_ids = {c.chunk_id for c in bm25_chunks}
    dense_ids = {c.chunk_id for c in dense_chunks}
    lexical_dense_overlap = len(bm25_ids.intersection(dense_ids))

    summary = {
        "query": query,
        "top_k": k,
        "lexical_dense_overlap_count": lexical_dense_overlap,
        "lexical_dense_overlap_pct": round(lexical_dense_overlap / max(k, 1) * 100.0, 1),
        "rank_shifts": rank_shifts,
        "latency_comparison_ms": {
            "bm25": bm25_ms,
            "dense": dense_ms,
            "hybrid": hybrid_ms,
            "reranked": reranked_ms,
        },
        "top_ranked_chunk_by_strategy": {
            "bm25": bm25_chunks[0].chunk_id if bm25_chunks else None,
            "dense": dense_chunks[0].chunk_id if dense_chunks else None,
            "hybrid": hybrid_chunks[0].chunk_id if hybrid_chunks else None,
            "reranked": reranked_chunks[0].chunk_id if reranked_chunks else None,
        },
    }

    strategies = {
        "bm25": RetrievalStrategyResult(
            strategy_name="BM25 Lexical Retrieval",
            retrieval_ms=bm25_ms,
            total_candidates=len(bm25_chunks),
            chunks=bm25_chunks,
        ),
        "dense": RetrievalStrategyResult(
            strategy_name="Dense Vector Retrieval",
            retrieval_ms=dense_ms,
            total_candidates=len(dense_chunks),
            chunks=dense_chunks,
        ),
        "hybrid": RetrievalStrategyResult(
            strategy_name="Hybrid Retrieval (RRF)",
            retrieval_ms=hybrid_ms,
            total_candidates=len(hybrid_chunks),
            chunks=hybrid_chunks,
        ),
        "reranked": RetrievalStrategyResult(
            strategy_name="Hybrid + Cross-Encoder Reranking",
            retrieval_ms=reranked_ms,
            total_candidates=len(reranked_chunks),
            chunks=reranked_chunks,
        ),
    }

    return RetrievalComparisonResponse(
        query=query,
        top_k=k,
        strategies=strategies,
        summary=summary,
    )

