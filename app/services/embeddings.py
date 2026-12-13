"""Embedding service supporting unified SentenceTransformers, OpenAI, and explicit Mock."""

import re
import math
import hashlib
import logging
from typing import List, Dict, Optional, Tuple, Any
from langchain_core.embeddings import Embeddings

from app.config import get_settings

logger = logging.getLogger("rag_system.embeddings")


class EmbeddingModelLoadError(RuntimeError):
    """Raised when a configured learned embedding model fails to load."""


class EmbeddingProviderError(RuntimeError):
    """Raised when an external embedding provider request fails (timeout, rate limit, auth, API error)."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _redact_credentials(text: str, extra_secrets: Optional[List[Optional[str]]] = None) -> str:
    """Strip API keys and bearer tokens from exception strings before logging or returning to callers."""
    cleaned = text or ""
    for secret in extra_secrets or []:
        if secret and len(secret) > 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(r"\bsk-[A-Za-z0-9_-]{6,}\b", "sk-[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._-]{8,}", r"\1[REDACTED]", cleaned)
    return cleaned


class SentenceTransformerEmbeddings(Embeddings):
    """Local neural dense embedding model using sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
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
            normalize_embeddings=self.normalize_embeddings,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(
            [text],
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
        )[0]
        return vector.tolist()


class TimedOpenAIEmbeddings(Embeddings):
    """Wrapper around langchain_openai.OpenAIEmbeddings enforcing timeouts, retries, and secret-safe errors."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        request_timeout: float = 30.0,
        max_retries: int = 2,
        dimension: Optional[int] = None,
    ):
        from langchain_openai import OpenAIEmbeddings

        self.model_name = model_name
        self._api_key = api_key
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.dimension = dimension

        kwargs: Dict[str, Any] = {
            "model": model_name,
            "openai_api_key": api_key,
            "request_timeout": request_timeout,
            "max_retries": max_retries,
        }
        self._client = OpenAIEmbeddings(**kwargs)

    def _translate_error(self, exc: Exception) -> EmbeddingProviderError:
        exc_name = type(exc).__name__
        safe_msg = _redact_credentials(str(exc), [self._api_key])
        lower = safe_msg.lower()
        if "timeout" in exc_name.lower() or "timed out" in lower:
            return EmbeddingProviderError(
                f"OpenAI embeddings request timed out after {self.request_timeout}s ({exc_name}). "
                "No silent fallback to mock embeddings is permitted.",
                status_code=504,
            )
        if "ratelimit" in exc_name.lower() or "429" in lower or "rate limit" in lower:
            return EmbeddingProviderError(
                f"OpenAI embeddings rate limit exceeded ({exc_name}). No mock fallback executed.",
                status_code=503,
            )
        if "authentication" in exc_name.lower() or "401" in lower or "invalid api key" in lower:
            return EmbeddingProviderError(
                "OpenAI embeddings authentication failed. Verify OPENAI_API_KEY.",
                status_code=502,
            )
        return EmbeddingProviderError(
            f"OpenAI embeddings request failed ({exc_name}): {safe_msg[:200]}",
            status_code=502,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            return self._client.embed_documents(texts)
        except EmbeddingProviderError:
            raise
        except Exception as exc:
            raise self._translate_error(exc) from exc

    def embed_query(self, text: str) -> List[float]:
        try:
            return self._client.embed_query(text)
        except EmbeddingProviderError:
            raise
        except Exception as exc:
            raise self._translate_error(exc) from exc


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


def get_active_embedding_identity() -> Dict[str, Any]:
    """Build complete, deterministic embedding identity descriptor for compatibility validation."""
    settings = get_settings()
    provider = settings.EMBEDDING_PROVIDER

    if provider == "sentence-transformers":
        impl_type = "SentenceTransformerEmbeddings"
        exec_mode = "real"
        model_id = settings.EMBEDDING_MODEL
    elif provider == "openai":
        impl_type = "TimedOpenAIEmbeddings"
        exec_mode = "real"
        model_id = settings.EMBEDDING_MODEL
    elif provider == "mock":
        impl_type = "DeterministicMockEmbeddings"
        exec_mode = "mock"
        model_id = f"deterministic-hash-{settings.EMBEDDING_DIM}d"
    else:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: '{provider}'")

    revision = (settings.EMBEDDING_MODEL_REVISION or "default").strip() or "default"
    return {
        "embedding_provider": provider,
        "embedding_model": model_id,
        "embedding_model_revision": revision,
        "embedding_implementation_type": impl_type,
        "embedding_execution_mode": exec_mode,
        "embedding_dim": int(settings.EMBEDDING_DIM),
        "embedding_normalize": bool(settings.EMBEDDING_NORMALIZE),
        "preprocessing_version": settings.PREPROCESSING_VERSION,
        "embedding_schema_version": int(settings.EMBEDDING_SCHEMA_VERSION),
    }


_embeddings_cache: Dict[Tuple[Any, ...], Embeddings] = {}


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
    normalize = settings.EMBEDDING_NORMALIZE
    timeout_s = settings.EMBEDDING_REQUEST_TIMEOUT_S
    max_retries = settings.EMBEDDING_MAX_RETRIES

    cache_key = (active_provider, active_model, active_dim, normalize, timeout_s, max_retries)
    if cache_key in _embeddings_cache:
        return _embeddings_cache[cache_key]

    if active_provider == "sentence-transformers":
        instance: Embeddings = SentenceTransformerEmbeddings(
            model_name=active_model,
            normalize_embeddings=normalize,
        )
    elif active_provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise EmbeddingProviderError(
                "OPENAI_API_KEY is required for OpenAIEmbeddings. "
                "Check your .env file or set EMBEDDING_PROVIDER='sentence-transformers'.",
                status_code=503,
            )
        instance = TimedOpenAIEmbeddings(
            model_name=active_model,
            api_key=settings.OPENAI_API_KEY,
            request_timeout=timeout_s,
            max_retries=max_retries,
            dimension=active_dim,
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
