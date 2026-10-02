"""Hybrid Retrieval combining ChromaDB Dense Search and BM25 Lexical Search via RRF."""

import re
import logging
from typing import List, Tuple, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import RetrievedChunk
from app.services.vector_store import get_vector_store_manager

logger = logging.getLogger("rag_system.hybrid")


def tokenize_for_bm25(text: str) -> List[str]:
    """Simple alphanumeric tokenizer for BM25 search."""
    return re.findall(r"\w+", text.lower())


class BM25Manager:
    """Manages the BM25 index over all indexed document chunks."""

    def __init__(self):
        self.chunk_ids: List[str] = []
        self.documents: List[Document] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        self._rebuild_index()

    def _rebuild_index(self):
        """Rebuild BM25 index from persistent ChromaDB collection."""
        store = get_vector_store_manager()
        try:
            results = store.collection.get(include=["documents", "metadatas"])
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])
            ids = results.get("ids", [])

            self.chunk_ids = []
            self.documents = []
            self.tokenized_corpus = []

            for cid, doc_text, meta in zip(ids, docs, metas):
                self.chunk_ids.append(cid)
                self.documents.append(Document(page_content=doc_text, metadata=meta or {}))
                self.tokenized_corpus.append(tokenize_for_bm25(doc_text))

            if self.tokenized_corpus:
                self.bm25 = BM25Okapi(self.tokenized_corpus)
            else:
                self.bm25 = None
        except Exception as e:
            logger.warning(f"Could not build BM25 index from vector store: {e}")
            self.bm25 = None

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """Return top_k chunks matching query with BM25 scores."""
        if not self.bm25 or not self.chunk_ids:
            self._rebuild_index()
            if not self.bm25:
                return []

        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        scored_pairs = list(zip(self.documents, scores))
        # Sort descending by BM25 score
        scored_pairs.sort(key=lambda x: x[1], reverse=True)

        # Normalize positive scores to [0.0, 1.0]
        max_score = scored_pairs[0][1] if scored_pairs and scored_pairs[0][1] > 0 else 1.0
        results: List[Tuple[Document, float]] = []
        for doc, raw_score in scored_pairs[:top_k]:
            if raw_score > 0:
                normalized = round(min(1.0, raw_score / max_score), 4)
                results.append((doc, normalized))

        return results


_bm25_instance: Optional[BM25Manager] = None


def get_bm25_manager() -> BM25Manager:
    """Singleton getter for BM25 index manager."""
    global _bm25_instance
    if _bm25_instance is None:
        _bm25_instance = BM25Manager()
    return _bm25_instance


def reset_bm25_manager() -> None:
    """Reset BM25 manager singleton."""
    global _bm25_instance
    _bm25_instance = None


def hybrid_search(
    query: str,
    top_k: int = 8,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """Execute hybrid retrieval combining dense vector search and BM25 via Reciprocal Rank Fusion (RRF).

    Returns candidates with dense_rank, bm25_rank, and composite rrf_score.
    """
    store = get_vector_store_manager()
    bm25_mgr = get_bm25_manager()

    # 1. Dense retrieval candidates
    dense_results = store.similarity_search_with_score(query, top_k=top_k * 2)

    # 2. BM25 lexical candidates
    bm25_results = bm25_mgr.search(query, top_k=top_k * 2)

    # 3. Reciprocal Rank Fusion (RRF)
    # Maps chunk_id -> dict
    combined: Dict[str, Dict[str, Any]] = {}

    for rank, (doc, dense_score) in enumerate(dense_results, start=1):
        cid = doc.metadata.get("chunk_id", f"dense_{rank}")
        combined[cid] = {
            "document": doc,
            "dense_rank": rank,
            "dense_score": dense_score,
            "bm25_rank": None,
            "bm25_score": 0.0,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    for rank, (doc, bm25_score) in enumerate(bm25_results, start=1):
        cid = doc.metadata.get("chunk_id", f"bm25_{rank}")
        if cid in combined:
            combined[cid]["bm25_rank"] = rank
            combined[cid]["bm25_score"] = bm25_score
            combined[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
        else:
            combined[cid] = {
                "document": doc,
                "dense_rank": None,
                "dense_score": 0.0,
                "bm25_rank": rank,
                "bm25_score": bm25_score,
                "rrf_score": 1.0 / (rrf_k + rank),
            }

    # Sort candidates by combined RRF score
    ranked_candidates = list(combined.values())
    ranked_candidates.sort(key=lambda x: x["rrf_score"], reverse=True)

    # Scale RRF scores to [0.0, 1.0] for consistent reporting
    max_rrf = ranked_candidates[0]["rrf_score"] if ranked_candidates else 1.0
    for cand in ranked_candidates:
        cand["normalized_rrf_score"] = round(cand["rrf_score"] / max_rrf, 4)

    return ranked_candidates[:top_k]
