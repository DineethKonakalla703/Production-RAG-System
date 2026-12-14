"""Hybrid Retrieval combining ChromaDB Dense Search and BM25 Lexical Search via Linear Fusion & RRF."""

import re
import pickle
import hashlib
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.config import get_settings
from app.services.vector_store import (
    VectorStoreManager,
    get_vector_store_manager,
    register_store_mutation_hook,
)

logger = logging.getLogger("rag_system.hybrid")


def tokenize_for_bm25(text: str) -> List[str]:
    """Alphanumeric tokenizer stripping 1-character noise tokens for BM25."""
    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]


class BM25Manager:
    """Manages a synchronized BM25 index over all indexed chunks in a VectorStoreManager."""

    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        self._explicit_store = vector_store
        self.chunk_ids: List[str] = []
        self.documents: List[Document] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.corpus_hash: str = ""
        self._dirty: bool = True

        register_store_mutation_hook(self._on_store_mutated)
        self._rebuild_index()

    def _get_store(self) -> VectorStoreManager:
        return self._explicit_store if self._explicit_store is not None else get_vector_store_manager()

    def _on_store_mutated(self, persist_dir_resolved: str, collection_name: str) -> None:
        store = self._get_store()
        if (
            str(store.persist_dir.resolve()) == persist_dir_resolved
            and store.collection_name == collection_name
        ):
            self.invalidate()

    def invalidate(self) -> None:
        """Mark index dirty so the next query rebuilds from ChromaDB."""
        self._dirty = True

    def _rebuild_index(self) -> None:
        """Rebuild BM25 index from the bound persistent ChromaDB collection."""
        store = self._get_store()
        try:
            results = store.collection.get(include=["documents", "metadatas"])
            docs = results.get("documents") or []
            metas = results.get("metadatas") or []
            ids = results.get("ids") or []

            self.chunk_ids = []
            self.documents = []
            self.tokenized_corpus = []

            hasher = hashlib.sha256()
            for cid, doc_text, meta in zip(ids, docs, metas):
                enriched_meta = dict(meta or {})
                if not store.is_chunk_active_version(enriched_meta):
                    continue
                if "chunk_id" not in enriched_meta:
                    enriched_meta["chunk_id"] = enriched_meta.get("passage_id", cid)
                self.chunk_ids.append(cid)
                self.documents.append(Document(page_content=doc_text, metadata=enriched_meta))
                self.tokenized_corpus.append(tokenize_for_bm25(doc_text))
                hasher.update(cid.encode("utf-8"))

            self.corpus_hash = hasher.hexdigest()
            self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None
            self._dirty = False
            logger.debug(f"BM25 index rebuilt: {len(self.chunk_ids)} chunks.")
        except Exception as e:
            logger.warning(f"Could not build BM25 index from vector store: {e}")
            self.bm25 = None
            self._dirty = False

    def save_cache(self, cache_path: Path) -> None:
        """Persist serialized BM25 index with corpus hash verification."""
        if self._dirty:
            self._rebuild_index()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(
                {
                    "bm25": self.bm25,
                    "chunk_ids": self.chunk_ids,
                    "documents": self.documents,
                    "corpus_hash": self.corpus_hash,
                },
                f,
            )

    def load_cache(self, cache_path: Path) -> bool:
        """Load cached BM25 index if it matches the bound collection's current corpus."""
        if not cache_path.exists():
            return False
        store = self._get_store()
        current_ids = (store.collection.get(include=[]) or {}).get("ids") or []
        hasher = hashlib.sha256()
        for cid in current_ids:
            hasher.update(cid.encode("utf-8"))
        expected_hash = hasher.hexdigest()

        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if data.get("corpus_hash") != expected_hash:
            logger.info("BM25 cache hash mismatch with collection; rebuilding.")
            return False

        self.bm25 = data["bm25"]
        self.chunk_ids = data["chunk_ids"]
        self.documents = data["documents"]
        self.corpus_hash = expected_hash
        self._dirty = False
        return True

    def search_with_raw(self, query: str, top_k: int = 10) -> List[Tuple[Document, float, float]]:
        """Return top_k matches as (Document, normalized_score, raw_bm25_score)."""
        if self._dirty or not self.bm25 or not self.chunk_ids:
            self._rebuild_index()
            if not self.bm25:
                return []

        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []

        # BM25Okapi IDF collapses to <= 0 when a corpus contains only 1 document
        if len(self.documents) == 1:
            doc_tokens = set(self.tokenized_corpus[0])
            overlap = sum(1 for t in set(tokens) if t in doc_tokens)
            if overlap > 0:
                score = round(overlap / len(set(tokens)), 4)
                return [(self.documents[0], score, score)]
            return []

        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]

        max_score = float(scores[top_indices[0]]) if len(top_indices) > 0 and scores[top_indices[0]] > 0 else 1.0
        results: List[Tuple[Document, float, float]] = []
        for idx in top_indices:
            raw_score = float(scores[idx])
            if raw_score > 0:
                normalized = round(min(1.0, raw_score / max_score), 4)
                results.append((self.documents[int(idx)], normalized, raw_score))
        return results

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """Return top_k chunks matching query with normalized BM25 scores in (0.0, 1.0]."""
        return [(doc, norm) for doc, norm, _ in self.search_with_raw(query, top_k=top_k)]


_bm25_instance: Optional[BM25Manager] = None


def get_bm25_manager() -> BM25Manager:
    """Singleton getter for default application BM25 index manager."""
    global _bm25_instance
    if _bm25_instance is None:
        _bm25_instance = BM25Manager()
    return _bm25_instance


def reset_bm25_manager() -> None:
    """Reset BM25 manager singleton."""
    global _bm25_instance
    _bm25_instance = None


def _resolve_chunk_id(doc: Document, fallback: str) -> str:
    return doc.metadata.get("chunk_id") or doc.metadata.get("passage_id") or fallback


def linear_hybrid_search(
    query: str,
    top_k: int = 8,
    alpha: float = 0.5,
    candidate_pool: Optional[int] = None,
    store: Optional[VectorStoreManager] = None,
    bm25_mgr: Optional[BM25Manager] = None,
) -> List[Dict[str, Any]]:
    """Combine dense cosine similarity and min-max normalized BM25 score linearly."""
    settings = get_settings()
    active_store = store or get_vector_store_manager()
    active_bm25 = bm25_mgr or get_bm25_manager()
    pool = candidate_pool or max(top_k * 2, settings.RETRIEVAL_CANDIDATE_POOL)

    dense_results = active_store.similarity_search_with_score(query, top_k=pool)
    bm25_raw_results = active_bm25.search_with_raw(query, top_k=pool)

    max_bm25 = max((raw for _, _, raw in bm25_raw_results), default=0.0)
    if max_bm25 <= 0.0:
        max_bm25 = 1.0

    combined: Dict[str, Dict[str, Any]] = {}
    for rank, (doc, dense_score) in enumerate(dense_results, start=1):
        cid = _resolve_chunk_id(doc, f"dense_{rank}")
        combined[cid] = {
            "document": doc,
            "dense_rank": rank,
            "dense_score": float(dense_score),
            "bm25_rank": None,
            "bm25_score": 0.0,
            "linear_score": alpha * float(dense_score),
        }

    for rank, (doc, norm_bm25, raw_bm25) in enumerate(bm25_raw_results, start=1):
        cid = _resolve_chunk_id(doc, f"bm25_{rank}")
        b_norm = raw_bm25 / max_bm25
        if cid in combined:
            combined[cid]["bm25_rank"] = rank
            combined[cid]["bm25_score"] = norm_bm25
            combined[cid]["linear_score"] += (1.0 - alpha) * b_norm
        else:
            combined[cid] = {
                "document": doc,
                "dense_rank": None,
                "dense_score": 0.0,
                "bm25_rank": rank,
                "bm25_score": norm_bm25,
                "linear_score": (1.0 - alpha) * b_norm,
            }

    ranked = list(combined.values())
    ranked.sort(key=lambda x: x["linear_score"], reverse=True)
    for item in ranked:
        item["normalized_score"] = round(min(1.0, max(0.0, item["linear_score"])), 4)
    return ranked[:top_k]


def hybrid_search(
    query: str,
    top_k: int = 8,
    rrf_k: Optional[int] = None,
    candidate_pool: Optional[int] = None,
    store: Optional[VectorStoreManager] = None,
    bm25_mgr: Optional[BM25Manager] = None,
) -> List[Dict[str, Any]]:
    """Execute hybrid retrieval combining dense vector search and BM25 via Reciprocal Rank Fusion (RRF)."""
    settings = get_settings()
    k_val = rrf_k if rrf_k is not None else settings.RRF_K
    pool = candidate_pool or max(top_k * 2, settings.RETRIEVAL_CANDIDATE_POOL)

    active_store = store or get_vector_store_manager()
    active_bm25 = bm25_mgr or get_bm25_manager()

    dense_results = active_store.similarity_search_with_score(query, top_k=pool)
    bm25_results = active_bm25.search(query, top_k=pool)

    combined: Dict[str, Dict[str, Any]] = {}

    for rank, (doc, dense_score) in enumerate(dense_results, start=1):
        cid = _resolve_chunk_id(doc, f"dense_{rank}")
        combined[cid] = {
            "document": doc,
            "dense_rank": rank,
            "dense_score": dense_score,
            "bm25_rank": None,
            "bm25_score": 0.0,
            "rrf_score": 1.0 / (k_val + rank),
        }

    for rank, (doc, bm25_score) in enumerate(bm25_results, start=1):
        cid = _resolve_chunk_id(doc, f"bm25_{rank}")
        if cid in combined:
            combined[cid]["bm25_rank"] = rank
            combined[cid]["bm25_score"] = bm25_score
            combined[cid]["rrf_score"] += 1.0 / (k_val + rank)
        else:
            combined[cid] = {
                "document": doc,
                "dense_rank": None,
                "dense_score": 0.0,
                "bm25_rank": rank,
                "bm25_score": bm25_score,
                "rrf_score": 1.0 / (k_val + rank),
            }

    ranked_candidates = list(combined.values())
    ranked_candidates.sort(key=lambda x: x["rrf_score"], reverse=True)

    max_rrf = ranked_candidates[0]["rrf_score"] if ranked_candidates else 1.0
    for cand in ranked_candidates:
        cand["normalized_rrf_score"] = round(cand["rrf_score"] / max_rrf, 4)

    return ranked_candidates[:top_k]
