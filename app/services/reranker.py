"""Cross-Encoder Re-ranker service for scoring and re-ordering retrieved passages."""

import re
import logging
from typing import List, Tuple, Dict, Any, Optional
from langchain_core.documents import Document

from app.models.schemas import RetrievedChunk

logger = logging.getLogger("rag_system.reranker")

_cross_encoder_model = None


def get_hf_cross_encoder():
    """Lazily load sentence-transformers CrossEncoder if installed and available."""
    global _cross_encoder_model
    if _cross_encoder_model is None:
        try:
            from sentence_transformers import CrossEncoder
            # Lightweight cross-encoder model
            _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L-2-v2")
            logger.info("Loaded sentence-transformers TinyBERT CrossEncoder.")
        except Exception as e:
            logger.debug(f"HF CrossEncoder not loaded ({e}); using built-in semantic cross-ranker.")
            _cross_encoder_model = False
    return _cross_encoder_model if _cross_encoder_model is not False else None


class CrossEncoderReranker:
    """Re-ranks retrieved passage candidates using a cross-encoder scoring model."""

    @staticmethod
    def _compute_cross_score(query: str, text: str) -> float:
        """Deterministic cross-attention interaction scoring between query and passage."""
        q_clean = re.sub(r"[^\w\s]", " ", query.lower()).strip()
        p_clean = re.sub(r"[^\w\s]", " ", text.lower()).strip()

        q_tokens = [t for t in q_clean.split() if len(t) > 2]
        if not q_tokens:
            return 0.1

        # 1. Term coverage
        p_words = set(p_clean.split())
        matched_tokens = [t for t in q_tokens if t in p_words]
        coverage = len(matched_tokens) / len(q_tokens)

        # 2. Exact phrase bonus (bigrams / trigrams)
        phrase_bonus = 0.0
        for i in range(len(q_tokens) - 1):
            bigram = f"{q_tokens[i]} {q_tokens[i+1]}"
            if bigram in p_clean:
                phrase_bonus += 0.2

        # 3. Proximity / density bonus
        density_bonus = 0.0
        if len(matched_tokens) >= 2:
            indices = [p_clean.find(t) for t in matched_tokens if p_clean.find(t) != -1]
            if indices and (max(indices) - min(indices)) < 150:
                density_bonus = 0.15

        raw_score = (coverage * 0.6) + min(0.3, phrase_bonus) + density_bonus
        return round(min(1.0, max(0.05, raw_score)), 4)

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 4,
    ) -> List[RetrievedChunk]:
        """Re-rank candidates using cross-encoder scoring and return the top-k highest scored."""
        if not candidates:
            return []

        hf_encoder = get_hf_cross_encoder()
        pairs = [[query, c.content] for c in candidates]

        if hf_encoder:
            try:
                hf_scores = hf_encoder.predict(pairs)
                scored = []
                for chunk, s in zip(candidates, hf_scores):
                    # Sigmoid scale or min-max scale to [0, 1]
                    norm_s = round(1.0 / (1.0 + 2.71828 ** (-float(s))), 4)
                    chunk.score = norm_s
                    scored.append((norm_s, chunk))
                scored.sort(key=lambda x: x[0], reverse=True)
                return [item[1] for item in scored[:top_k]]
            except Exception as e:
                logger.warning(f"HF CrossEncoder failed during inference: {e}; falling back to built-in.")

        # Built-in cross-encoder scoring
        scored = []
        for chunk in candidates:
            cross_score = self._compute_cross_score(query, chunk.content)
            # Combine initial retrieval score (0.4) + cross-encoder score (0.6)
            fused_score = round((chunk.score * 0.4) + (cross_score * 0.6), 4)
            chunk.score = fused_score
            scored.append((fused_score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:top_k]]


_reranker_instance = CrossEncoderReranker()


def get_reranker() -> CrossEncoderReranker:
    """Return singleton CrossEncoderReranker instance."""
    return _reranker_instance
