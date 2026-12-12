"""Cross-Encoder Re-ranker service for scoring and re-ordering retrieved passages."""

import re
import math
import logging
from typing import List, Dict, Optional

from app.config import get_settings
from app.models.schemas import RetrievedChunk

logger = logging.getLogger("rag_system.reranker")

_cross_encoder_cache: Dict[str, object] = {}


class RerankerModelLoadError(RuntimeError):
    """Raised when the configured Cross-Encoder reranker fails to load or run."""


def get_hf_cross_encoder(
    model_name: Optional[str] = None,
    strict: Optional[bool] = None,
):
    """Lazily load and cache sentence-transformers CrossEncoder without silent fallback in strict mode."""
    settings = get_settings()
    target_model = model_name or settings.RERANKER_MODEL
    is_strict = settings.STRICT_MODEL_LOADING if strict is None else strict

    if target_model in _cross_encoder_cache:
        return _cross_encoder_cache[target_model]

    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        if is_strict:
            raise RerankerModelLoadError(
                "sentence-transformers is required for CrossEncoder reranking."
            ) from exc
        return None

    # Check local cache first so offline cached environments never stall on Hub HTTP calls
    try:
        encoder = CrossEncoder(target_model, local_files_only=True)
        logger.info(f"Loaded local cached CrossEncoder '{target_model}'.")
        _cross_encoder_cache[target_model] = encoder
        return encoder
    except Exception as local_exc:
        logger.info(f"Local cache miss for CrossEncoder '{target_model}' ({local_exc}); attempting download.")
        try:
            encoder = CrossEncoder(target_model, local_files_only=False)
            logger.info(f"Loaded CrossEncoder '{target_model}' from HuggingFace Hub.")
            _cross_encoder_cache[target_model] = encoder
            return encoder
        except Exception as hub_exc:
            if is_strict:
                raise RerankerModelLoadError(
                    f"Failed to load CrossEncoder '{target_model}'. "
                    "Silent fallback to lexical heuristics is disabled."
                ) from hub_exc
            logger.warning(f"CrossEncoder load failed ({hub_exc}) with STRICT_MODEL_LOADING=False.")
            return None


def reset_reranker_cache() -> None:
    """Clear cached CrossEncoder models (primarily for tests)."""
    _cross_encoder_cache.clear()


class CrossEncoderReranker:
    """Re-ranks retrieved passage candidates using a cross-encoder scoring model."""

    @staticmethod
    def _compute_heuristic_score(query: str, text: str) -> float:
        """Deterministic lexical interaction scoring (used ONLY when RERANKER_PROVIDER='heuristic')."""
        q_clean = re.sub(r"[^\w\s]", " ", query.lower()).strip()
        p_clean = re.sub(r"[^\w\s]", " ", text.lower()).strip()

        q_tokens = [t for t in q_clean.split() if len(t) > 2]
        if not q_tokens:
            return 0.1

        p_words = set(p_clean.split())
        matched_tokens = [t for t in q_tokens if t in p_words]
        coverage = len(matched_tokens) / len(q_tokens)

        phrase_bonus = 0.0
        for i in range(len(q_tokens) - 1):
            bigram = f"{q_tokens[i]} {q_tokens[i + 1]}"
            if bigram in p_clean:
                phrase_bonus += 0.2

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
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Re-rank candidates using configured reranker provider and return top-k."""
        if not candidates:
            return []

        settings = get_settings()
        active_provider = provider or settings.RERANKER_PROVIDER

        if active_provider == "none":
            return list(candidates[:top_k])

        if active_provider == "cross-encoder":
            hf_encoder = get_hf_cross_encoder(
                model_name=model_name or settings.RERANKER_MODEL,
                strict=settings.STRICT_MODEL_LOADING,
            )
            if hf_encoder is None:
                raise RerankerModelLoadError("CrossEncoder unavailable while RERANKER_PROVIDER='cross-encoder'.")

            pairs = [[query, c.content] for c in candidates]
            try:
                hf_scores = hf_encoder.predict(pairs)
            except Exception as exc:
                raise RerankerModelLoadError(f"CrossEncoder inference failed: {exc}") from exc

            scored = []
            for chunk, raw_logit in zip(candidates, hf_scores):
                clamped = max(-60.0, min(60.0, float(raw_logit)))
                sigmoid_score = round(1.0 / (1.0 + math.exp(-clamped)), 4)
                chunk_copy = chunk.model_copy(update={"score": sigmoid_score})
                scored.append((float(raw_logit), chunk_copy))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [item[1] for item in scored[:top_k]]

        if active_provider == "heuristic":
            scored = []
            for chunk in candidates:
                h_score = self._compute_heuristic_score(query, chunk.content)
                fused_score = round((chunk.score * 0.4) + (h_score * 0.6), 4)
                chunk_copy = chunk.model_copy(update={"score": fused_score})
                scored.append((fused_score, chunk_copy))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [item[1] for item in scored[:top_k]]

        raise ValueError(f"Unsupported RERANKER_PROVIDER: '{active_provider}'")


_reranker_instance = CrossEncoderReranker()


def get_reranker() -> CrossEncoderReranker:
    """Return singleton CrossEncoderReranker instance."""
    return _reranker_instance
