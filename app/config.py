"""Application configuration management with Pydantic Settings."""

import json
import logging
from pathlib import Path
from typing import Optional, Literal, Dict, Any, List
from urllib.parse import urlparse
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("rag_system.config")


class Settings(BaseSettings):
    """Production RAG application settings with runtime validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Core Application & Security Boundary
    APP_ENV: Literal["development", "production", "test"] = "development"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000
    LOG_LEVEL: str = "INFO"
    AUTH_ENABLED: bool = True
    APP_ACCESS_TOKEN: Optional[str] = None
    CORS_ALLOWED_ORIGINS: str = "http://127.0.0.1:8501,http://localhost:8501"
    CORS_ALLOW_CREDENTIALS: bool = False

    # Storage Paths
    UPLOAD_DIR: Path = Path("data/uploads")
    CHROMA_PERSIST_DIR: Path = Path("data/chroma")
    CHROMA_COLLECTION_NAME: str = "rag_documents"
    MAX_UPLOAD_SIZE_MB: int = Field(default=25, ge=1, le=100)
    MAX_PDF_PAGES: int = Field(default=200, ge=1, le=5000)
    MAX_EXTRACTED_TEXT_CHARS: int = Field(default=2_000_000, ge=1000, le=50_000_000)

    # Chunking & Processing
    CHUNK_SIZE: int = Field(default=800, ge=100, le=4000)
    CHUNK_OVERLAP: int = Field(default=150, ge=0, le=1000)

    # Retrieval & Reranking Configuration
    TOP_K: int = Field(default=4, ge=1, le=20)
    RETRIEVAL_CANDIDATE_POOL: int = Field(default=20, ge=4, le=100)
    RRF_K: int = Field(default=60, ge=1, le=1000)
    SIMILARITY_SCORE_THRESHOLD: float = Field(default=0.05, ge=0.0, le=1.0)
    ABSTENTION_MIN_DENSE_SCORE: float = Field(default=0.28, ge=0.0, le=1.0)
    ABSTENTION_MIN_LEXICAL_OVERLAP: float = Field(default=0.20, ge=0.0, le=1.0)
    TELEMETRY_AUDIT_MAX_ENTRIES: int = Field(default=2000, ge=100, le=50000)
    RERANKER_PROVIDER: Literal["cross-encoder", "heuristic", "none"] = "cross-encoder"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    STRICT_MODEL_LOADING: bool = True

    # LLM Configuration
    LLM_PROVIDER: Literal["mock", "openai"] = "mock"
    LLM_MODEL: str = "mock-rag-model"
    LLM_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=1.0)
    LLM_MAX_TOKENS: int = Field(default=1024, ge=64, le=4096)
    LLM_REQUEST_TIMEOUT_S: float = Field(default=30.0, ge=1.0, le=300.0)
    LLM_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    OPENAI_API_KEY: Optional[str] = None

    # Embedding Configuration (unified learned MiniLM default)
    EMBEDDING_PROVIDER: Literal["sentence-transformers", "openai", "mock"] = "sentence-transformers"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_MODEL_REVISION: Optional[str] = None
    EMBEDDING_DIM: int = Field(default=384, ge=32, le=4096)
    EMBEDDING_NORMALIZE: bool = True
    EMBEDDING_REQUEST_TIMEOUT_S: float = Field(default=30.0, ge=1.0, le=300.0)
    EMBEDDING_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    PREPROCESSING_VERSION: str = "clean_v1_recursive_800_150"
    EMBEDDING_SCHEMA_VERSION: int = 2

    # Observability - LangSmith
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGCHAIN_API_KEY: Optional[str] = None
    LANGCHAIN_PROJECT: str = "production-rag-system"

    # Observability - Arize Phoenix
    ENABLE_PHOENIX: bool = False
    PHOENIX_COLLECTOR_ENDPOINT: str = "http://localhost:6006"

    # Evaluation Paths
    EVALUATION_DATASET_PATH: Path = Path("data/evaluation/dataset.json")
    EVALUATION_RESULTS_DIR: Path = Path("data/evaluation/results")

    @field_validator("CORS_ALLOWED_ORIGINS")
    @classmethod
    def validate_cors_origins(cls, v: str) -> str:
        origins = cls._parse_origins_raw(v)
        if not origins:
            raise ValueError("CORS_ALLOWED_ORIGINS must specify at least one explicit origin URL.")
        for origin in origins:
            if origin == "*":
                raise ValueError(
                    "Wildcard '*' in CORS_ALLOWED_ORIGINS is disallowed; configure explicit origin URLs."
                )
            parsed = urlparse(origin)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    f"Invalid CORS origin '{origin}'. Expected explicit http:// or https:// URL."
                )
        return ",".join(origins)

    @staticmethod
    def _parse_origins_raw(raw: str) -> List[str]:
        text = (raw or "").strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    return [str(item).strip().rstrip("/") for item in loaded if str(item).strip()]
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in CORS_ALLOWED_ORIGINS: {exc}") from exc
        return [item.strip().rstrip("/") for item in text.split(",") if item.strip()]

    def get_cors_origins(self) -> List[str]:
        """Return validated list of allowed browser CORS origins."""
        return self._parse_origins_raw(self.CORS_ALLOWED_ORIGINS)

    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("CHUNK_SIZE", 800)
        if v >= chunk_size:
            raise ValueError(f"CHUNK_OVERLAP ({v}) must be strictly less than CHUNK_SIZE ({chunk_size})")
        return v

    @model_validator(mode="after")
    def validate_provider_keys(self) -> "Settings":
        """Verify API keys and security invariants while keeping local/mock providers keyless."""
        origins = self.get_cors_origins()
        if self.CORS_ALLOW_CREDENTIALS and "*" in origins:
            raise ValueError("CORS_ALLOW_CREDENTIALS=True cannot be combined with wildcard '*'.")
        if self.APP_ENV == "production":
            if not self.AUTH_ENABLED:
                raise ValueError("AUTH_ENABLED must be True when APP_ENV='production'.")
            token = (self.APP_ACCESS_TOKEN or "").strip()
            if len(token) < 16:
                raise ValueError(
                    "APP_ACCESS_TOKEN (at least 16 characters) is required when APP_ENV='production'."
                )
        if self.LLM_PROVIDER == "openai" and not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY environment variable is required when LLM_PROVIDER is set to 'openai'. "
                "Set OPENAI_API_KEY in your .env file or choose LLM_PROVIDER='mock'."
            )
        if self.EMBEDDING_PROVIDER == "openai" and not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY environment variable is required when EMBEDDING_PROVIDER is set to 'openai'. "
                "Set OPENAI_API_KEY in your .env file or choose EMBEDDING_PROVIDER='sentence-transformers'."
            )
        if self.LANGCHAIN_TRACING_V2 and not self.LANGCHAIN_API_KEY:
            logger.warning(
                "LANGCHAIN_TRACING_V2 is enabled but LANGCHAIN_API_KEY is not set. LangSmith tracing will be inactive."
            )
        return self

    def ensure_directories(self) -> None:
        """Create necessary directories safely."""
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        self.EVALUATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        if self.EVALUATION_DATASET_PATH.parent:
            self.EVALUATION_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

    def get_public_status(self) -> Dict[str, Any]:
        """Return safe, non-sensitive system status for authenticated diagnostics and UI."""
        return {
            "app_env": self.APP_ENV,
            "app_host": self.APP_HOST,
            "app_port": self.APP_PORT,
            "auth_enabled": self.AUTH_ENABLED,
            "access_token_configured": bool((self.APP_ACCESS_TOKEN or "").strip()),
            "cors_allowed_origins": self.get_cors_origins(),
            "cors_allow_credentials": self.CORS_ALLOW_CREDENTIALS,
            "llm_provider": self.LLM_PROVIDER,
            "llm_model": self.LLM_MODEL,
            "embedding_provider": self.EMBEDDING_PROVIDER,
            "embedding_model": self.EMBEDDING_MODEL,
            "embedding_model_revision": self.EMBEDDING_MODEL_REVISION,
            "embedding_dim": self.EMBEDDING_DIM,
            "embedding_normalize": self.EMBEDDING_NORMALIZE,
            "embedding_request_timeout_s": self.EMBEDDING_REQUEST_TIMEOUT_S,
            "embedding_max_retries": self.EMBEDDING_MAX_RETRIES,
            "reranker_provider": self.RERANKER_PROVIDER,
            "reranker_model": self.RERANKER_MODEL,
            "rrf_k": self.RRF_K,
            "retrieval_candidate_pool": self.RETRIEVAL_CANDIDATE_POOL,
            "similarity_score_threshold": self.SIMILARITY_SCORE_THRESHOLD,
            "abstention_min_dense_score": self.ABSTENTION_MIN_DENSE_SCORE,
            "abstention_min_lexical_overlap": self.ABSTENTION_MIN_LEXICAL_OVERLAP,
            "telemetry_audit_max_entries": self.TELEMETRY_AUDIT_MAX_ENTRIES,
            "strict_model_loading": self.STRICT_MODEL_LOADING,
            "chunk_size": self.CHUNK_SIZE,
            "chunk_overlap": self.CHUNK_OVERLAP,
            "top_k": self.TOP_K,
            "langsmith_tracing": bool(self.LANGCHAIN_TRACING_V2 and self.LANGCHAIN_API_KEY),
            "phoenix_tracing": bool(self.ENABLE_PHOENIX),
            "max_upload_size_mb": self.MAX_UPLOAD_SIZE_MB,
        }


_settings_instance: Optional[Settings] = None


def get_settings() -> Settings:
    """Singleton getter for application settings."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
        _settings_instance.ensure_directories()
    return _settings_instance


def reset_settings() -> None:
    """Reset settings singleton (used primarily in tests)."""
    global _settings_instance
    _settings_instance = None
