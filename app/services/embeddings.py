"""Embedding service supporting configurable providers (Mock, OpenAI)."""

import re
import math
import hashlib
from typing import List
from langchain_core.embeddings import Embeddings
from app.config import get_settings


class DeterministicMockEmbeddings(Embeddings):
    """Deterministic, keyless embedding model for testing and offline development.

    Generates normalized dense vectors (dim=128) based on bag-of-words and
    n-gram hashing, providing realistic cosine similarity properties without network calls.
    """

    def __init__(self, dimension: int = 128):
        self.dimension = dimension

    def _embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            return vec

        for token in tokens:
            # Deterministic bucket via sha256
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dimension
            sign = 1.0 if ((h >> 8) % 2 == 0) else -1.0
            vec[idx] += sign

        # Add 3-gram character hashes for sub-word similarity
        cleaned = re.sub(r"\s+", " ", text.lower().strip())
        for i in range(max(1, len(cleaned) - 2)):
            tri = cleaned[i : i + 3]
            h = int(hashlib.sha256(tri.encode("utf-8")).hexdigest(), 16)
            idx = (h >> 4) % self.dimension
            sign = 0.5 if ((h >> 12) % 2 == 0) else -0.5
            vec[idx] += sign

        # L2 Normalize
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-9:
            vec = [round(x / norm, 6) for x in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)


def get_embeddings_model() -> Embeddings:
    """Factory function returning the configured LangChain Embeddings instance."""
    settings = get_settings()

    if settings.EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required for OpenAIEmbeddings. "
                "Check your .env file or set EMBEDDING_PROVIDER=mock."
            )
        return OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )

    # Default to DeterministicMockEmbeddings
    return DeterministicMockEmbeddings()
