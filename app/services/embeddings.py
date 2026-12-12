"""Embedding service supporting unified SentenceTransformers, OpenAI, and explicit Mock."""

import re
import math
import hashlib
import logging
from typing import List, Dict, Optional, Tuple
from langchain_core.embeddings import Embeddings

from app.config import get_settings

logger = logging.getLogger("rag_system.embeddings")


class EmbeddingModelLoadError(RuntimeError):
    """Raised when a configured learned embedding model fails to load."""


class SentenceTransformerEmbeddings(Embeddings):
    """Local neural dense embedding model using sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = self._load_model(model_name)
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension", None
        )
        self.dimension: int = int((dim_fn() if dim_fn else None) or 384)

    @staticmethod
    def _load_model(model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelLoadError(
                "sentence-transformers is required for learned embeddings. "
                "Install it with `pip install sentence-transformers`."
            ) from exc

        # Try local HuggingFace cache first so cached offline environments never stall
        try:
            model = SentenceTransformer(model_name, local_files_only=True)
            logger.info(f"Loaded local cached embedding model '{model_name}'.")
            return model
        except Exception as local_exc:
            logger.info(
                f"Local cache miss for '{model_name}' ({local_exc}); attempting download."
            )
            try:
                model = SentenceTransformer(model_name, local_files_only=False)
                logger.info(f"Loaded embedding model '{model_name}' from HuggingFace Hub.")
                return model
            except Exception as hub_exc:
                raise EmbeddingModelLoadError(
                    f"Failed to load SentenceTransformer model '{model_name}'. "
                    "No silent fallback to mock embeddings is permitted."
                ) from hub_exc

    def embed_documents(self, texts: List[str], show_progress_bar: bool = False) -> List[List[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(
            [text],
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0]
        return vector.tolist()


class DeterministicMockEmbeddings(Embeddings):
    """Deterministic, keyless embedding model ONLY for explicitly configured offline testing.

    Generates normalized dense vectors (default dim=384) based on bag-of-words and
    n-gram hashing without network or neural dependencies.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def _embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            return vec

        for token in tokens:
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dimension
            sign = 1.0 if ((h >> 8) % 2 == 0) else -1.0
            vec[idx] += sign

        cleaned = re.sub(r"\s+", " ", text.lower().strip())
        for i in range(max(1, len(cleaned) - 2)):
            tri = cleaned[i : i + 3]
            h = int(hashlib.sha256(tri.encode("utf-8")).hexdigest(), 16)
            idx = (h >> 4) % self.dimension
            sign = 0.5 if ((h >> 12) % 2 == 0) else -0.5
            vec[idx] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-9:
            vec = [round(x / norm, 6) for x in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)


_embeddings_cache: Dict[Tuple[str, str, int], Embeddings] = {}


def get_embeddings_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
) -> Embeddings:
    """Factory function returning the configured, cached Embeddings instance."""
    settings = get_settings()
    active_provider = provider or settings.EMBEDDING_PROVIDER
    active_model = model_name or settings.EMBEDDING_MODEL
    active_dim = dimension or settings.EMBEDDING_DIM

    cache_key = (active_provider, active_model, active_dim)
    if cache_key in _embeddings_cache:
        return _embeddings_cache[cache_key]

    if active_provider == "sentence-transformers":
        instance: Embeddings = SentenceTransformerEmbeddings(model_name=active_model)
    elif active_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required for OpenAIEmbeddings. "
                "Check your .env file or set EMBEDDING_PROVIDER='sentence-transformers'."
            )
        instance = OpenAIEmbeddings(
            model=active_model,
            openai_api_key=settings.OPENAI_API_KEY,
        )
    elif active_provider == "mock":
        logger.warning("Using DeterministicMockEmbeddings (explicit mock mode).")
        instance = DeterministicMockEmbeddings(dimension=active_dim)
    else:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: '{active_provider}'")

    _embeddings_cache[cache_key] = instance
    return instance


def reset_embeddings_cache() -> None:
    """Clear cached embedding model instances (primarily for tests)."""
    _embeddings_cache.clear()
