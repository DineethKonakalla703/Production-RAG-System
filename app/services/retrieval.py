"""Unified Retrieval Service supporting BM25, Dense, Linear Hybrid, RRF Hybrid, and Cross-Encoder Re-ranking."""

import time
import logging
from typing import List, Tuple, Optional, Dict, Any, Literal
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import (
    RetrievedChunk,
    RetrievalStrategyResult,
    RetrievalComparisonResponse,
)
from app.services.vector_store import VectorStoreManager, get_vector_store_manager
from app.services.hybrid_retrieval import (
    BM25Manager,
    get_bm25_manager,
    hybrid_search,
    linear_hybrid_search,
    tokenize_for_bm25,
)
from app.services.reranker import get_reranker
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.retrieval")

_STOPWORDS = {
    "what", "is", "are", "was", "were", "who", "whom", "whose", "which", "when", "where",
    "why", "how", "the", "and", "for", "with", "that", "this", "from", "into", "about",
    "does", "did", "can", "could", "would", "should", "have", "has", "had", "not", "been",
}


def compute_lexical_coverage(question: str, passage_text: str) -> float:
    """Compute fraction of non-stopword query tokens present in passage text."""
    q_tokens = {t for t in tokenize_for_bm25(question) if t not in _STOPWORDS}
    if not q_tokens:
        return 0.0
    p_tokens = set(tokenize_for_bm25(passage_text))
    return sum(1 for tok in q_tokens if tok in p_tokens) / len(q_tokens)

RetrievalStrategyName = Literal[
    "bm25_only",
    "dense_only",
    "hybrid_linear",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
]


def _doc_to_chunk(doc: Document, score: float) -> RetrievedChunk:
    meta = doc.metadata or {}
    cid = meta.get("chunk_id") or meta.get("passage_id") or "unknown"
    return RetrievedChunk(
        chunk_id=cid,
        document_id=meta.get("document_id") or meta.get("article_title") or "unknown",
        filename=meta.get("filename") or meta.get("article_title") or "unknown",
        chunk_index=int(meta.get("chunk_index", 0)),
        content=doc.page_content,
        score=round(float(score), 4),
    )


def retrieve_with_breakdown(
    question: str,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
    use_hybrid: bool = True,
    use_reranker: bool = True,
    strategy: Optional[RetrievalStrategyName] = None,
    candidate_pool: Optional[int] = None,
    store: Optional[VectorStoreManager] = None,
    bm25_mgr: Optional[BM25Manager] = None,
) -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
    """Execute unified retrieval with exact stage-level timing breakdown."""
    settings = get_settings()
    k = top_k if top_k is not None else settings.TOP_K
    threshold = score_threshold if score_threshold is not None else settings.SIMILARITY_SCORE_THRESHOLD
    pool = candidate_pool if candidate_pool is not None else max(k * 2, settings.RETRIEVAL_CANDIDATE_POOL)

    if strategy is None:
        if use_hybrid and use_reranker:
            active_strategy: RetrievalStrategyName = "hybrid_rrf_rerank"
        elif use_hybrid:
            active_strategy = "hybrid_rrf"
        elif use_reranker:
            active_strategy = "dense_only"
        else:
            active_strategy = "dense_only"
    else:
        active_strategy = strategy

    active_store = store or get_vector_store_manager()
    active_bm25 = bm25_mgr or get_bm25_manager()

    t_start = time.perf_counter()
    rerank_ms = 0.0

    with trace_span(
        "retrieval.pipeline",
        {"question": question[:100], "top_k": k, "strategy": active_strategy},
    ):
        t_ret0 = time.perf_counter()
        raw_candidates: List[RetrievedChunk] = []
        max_dense_score = 0.0

        if active_strategy == "bm25_only":
            bm25_raw = active_bm25.search(query=question, top_k=pool)
            raw_candidates = [_doc_to_chunk(doc, score) for doc, score in bm25_raw]

        elif active_strategy == "dense_only":
            dense_raw = active_store.similarity_search_with_score(query=question, top_k=pool)
            max_dense_score = max((float(score) for _, score in dense_raw), default=0.0)
            raw_candidates = [_doc_to_chunk(doc, score) for doc, score in dense_raw]

        elif active_strategy == "hybrid_linear":
            lin_raw = linear_hybrid_search(
                query=question,
                top_k=pool,
                candidate_pool=pool,
                store=active_store,
                bm25_mgr=active_bm25,
            )
            max_dense_score = max((float(item.get("dense_score", 0.0)) for item in lin_raw), default=0.0)
            raw_candidates = [_doc_to_chunk(item["document"], item["normalized_score"]) for item in lin_raw]

        elif active_strategy in ("hybrid_rrf", "hybrid_rrf_rerank"):
            rrf_raw = hybrid_search(
                query=question,
                top_k=pool,
                rrf_k=settings.RRF_K,
                candidate_pool=pool,
                store=active_store,
                bm25_mgr=active_bm25,
            )
            max_dense_score = max((float(item.get("dense_score", 0.0)) for item in rrf_raw), default=0.0)
            raw_candidates = [_doc_to_chunk(item["document"], item["normalized_rrf_score"]) for item in rrf_raw]

        retrieval_stage_ms = (time.perf_counter() - t_ret0) * 1000.0

        # Second-stage Cross-Encoder reranking when enabled for this strategy
        if (active_strategy == "hybrid_rrf_rerank" or (strategy is None and use_reranker)) and raw_candidates:
            t_rerank0 = time.perf_counter()
            reranker = get_reranker()
            reranked_chunks = reranker.rerank(query=question, candidates=raw_candidates, top_k=k)
            rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0
        else:
            raw_candidates.sort(key=lambda x: x.score, reverse=True)
            reranked_chunks = raw_candidates[:k]

        threshold_passed = [c for c in reranked_chunks if c.score >= threshold]
        top1_lex_cov = (
            compute_lexical_coverage(question, threshold_passed[0].content)
            if threshold_passed
            else 0.0
        )

        abstained = False
        abstention_reason: Optional[str] = None
        if threshold > 0.0:
            if not threshold_passed:
                abstained = True
                abstention_reason = "below_similarity_threshold"
                final_chunks = []
            elif (
                active_strategy != "bm25_only"
                and max_dense_score < settings.ABSTENTION_MIN_DENSE_SCORE
                and top1_lex_cov < settings.ABSTENTION_MIN_LEXICAL_OVERLAP
            ):
                abstained = True
                abstention_reason = "insufficient_semantic_and_lexical_evidence"
                final_chunks = []
            else:
                final_chunks = threshold_passed
        else:
            final_chunks = threshold_passed

        total_ms = (time.perf_counter() - t_start) * 1000.0

        breakdown = {
            "strategy": active_strategy,
            "retrieval_stage_ms": round(retrieval_stage_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "total_ms": round(total_ms, 2),
            "candidate_pool_count": len(raw_candidates),
            "returned_count": len(final_chunks),
            "top1_score": round(float(reranked_chunks[0].score), 4) if reranked_chunks else 0.0,
            "max_dense_score": round(float(max_dense_score), 4),
            "top1_lexical_coverage": round(float(top1_lex_cov), 4),
            "abstained": abstained,
            "abstention_reason": abstention_reason,
        }
        logger.info(
            f"Retrieval ({active_strategy}) complete: {len(final_chunks)}/{len(raw_candidates)} chunks "
            f"passed gate (thr={threshold}, abstained={abstained}) in {total_ms:.2f}ms (rerank: {rerank_ms:.2f}ms)"
        )
        return final_chunks, breakdown


def retrieve_relevant_chunks(
    question: str,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
    use_hybrid: bool = True,
    use_reranker: bool = True,
    strategy: Optional[RetrievalStrategyName] = None,
    store: Optional[VectorStoreManager] = None,
    bm25_mgr: Optional[BM25Manager] = None,
) -> Tuple[List[RetrievedChunk], float]:
    """Retrieve relevant chunks using the unified retrieval pipeline."""
    chunks, breakdown = retrieve_with_breakdown(
        question=question,
        top_k=top_k,
        score_threshold=score_threshold,
        use_hybrid=use_hybrid,
        use_reranker=use_reranker,
        strategy=strategy,
        store=store,
        bm25_mgr=bm25_mgr,
    )
    return chunks, breakdown["total_ms"]


def compare_retrieval_strategies(
    query: str,
    top_k: int = 4,
    store: Optional[VectorStoreManager] = None,
    bm25_mgr: Optional[BM25Manager] = None,
) -> RetrievalComparisonResponse:
    """Execute retrieval strategies side-by-side for a single query via the unified pipeline."""
    settings = get_settings()
    k = top_k if top_k is not None else settings.TOP_K

    bm25_chunks, bm25_meta = retrieve_with_breakdown(
        question=query, top_k=k, score_threshold=0.0, strategy="bm25_only", store=store, bm25_mgr=bm25_mgr
    )
    dense_chunks, dense_meta = retrieve_with_breakdown(
        question=query, top_k=k, score_threshold=0.0, strategy="dense_only", store=store, bm25_mgr=bm25_mgr
    )
    hybrid_chunks, hybrid_meta = retrieve_with_breakdown(
        question=query, top_k=k, score_threshold=0.0, strategy="hybrid_rrf", store=store, bm25_mgr=bm25_mgr
    )
    reranked_chunks, rerank_meta = retrieve_with_breakdown(
        question=query, top_k=k, score_threshold=0.0, strategy="hybrid_rrf_rerank", store=store, bm25_mgr=bm25_mgr
    )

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
            "bm25": bm25_meta["total_ms"],
            "dense": dense_meta["total_ms"],
            "hybrid": hybrid_meta["total_ms"],
            "reranked": rerank_meta["total_ms"],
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
            retrieval_ms=bm25_meta["total_ms"],
            total_candidates=len(bm25_chunks),
            chunks=bm25_chunks,
        ),
        "dense": RetrievalStrategyResult(
            strategy_name="Dense Vector Retrieval (MiniLM)",
            retrieval_ms=dense_meta["total_ms"],
            total_candidates=len(dense_chunks),
            chunks=dense_chunks,
        ),
        "hybrid": RetrievalStrategyResult(
            strategy_name="Hybrid Retrieval (RRF)",
            retrieval_ms=hybrid_meta["total_ms"],
            total_candidates=len(hybrid_chunks),
            chunks=hybrid_chunks,
        ),
        "reranked": RetrievalStrategyResult(
            strategy_name="Hybrid + Cross-Encoder Reranking",
            retrieval_ms=rerank_meta["total_ms"],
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
