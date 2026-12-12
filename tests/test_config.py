"""Tests for application configuration validation and settings."""

import pytest
from app.config import Settings, get_settings


def test_default_settings_valid():
    """Default settings should enforce learned MiniLM embeddings and TinyBERT reranker."""
    settings = Settings()
    assert settings.EMBEDDING_PROVIDER == "sentence-transformers"
    assert settings.EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.EMBEDDING_DIM == 384
    assert settings.RERANKER_PROVIDER == "cross-encoder"
    assert settings.RERANKER_MODEL == "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    assert settings.STRICT_MODEL_LOADING is True
    assert settings.CHUNK_SIZE > settings.CHUNK_OVERLAP
    assert settings.MAX_UPLOAD_SIZE_MB > 0


def test_explicit_mock_settings_valid():
    """Explicit mock mode should be valid for offline testing."""
    settings = Settings(LLM_PROVIDER="mock", EMBEDDING_PROVIDER="mock")
    assert settings.LLM_PROVIDER == "mock"
    assert settings.EMBEDDING_PROVIDER == "mock"


def test_invalid_overlap_raises_error():
    """Overlap equal to or greater than chunk size must raise validation error."""
    with pytest.raises(ValueError, match="CHUNK_OVERLAP.*must be strictly less than CHUNK_SIZE"):
        Settings(
            CHUNK_SIZE=500,
            CHUNK_OVERLAP=500,
            LLM_PROVIDER="mock",
            EMBEDDING_PROVIDER="mock",
        )

    with pytest.raises(ValueError, match="CHUNK_OVERLAP.*must be strictly less than CHUNK_SIZE"):
        Settings(
            CHUNK_SIZE=300,
            CHUNK_OVERLAP=400,
            LLM_PROVIDER="mock",
            EMBEDDING_PROVIDER="mock",
        )


def test_missing_openai_key_raises_error():
    """Configuring openai provider without an API key must raise helpful validation error."""
    with pytest.raises(ValueError, match="OPENAI_API_KEY environment variable is required"):
        Settings(
            LLM_PROVIDER="openai",
            OPENAI_API_KEY=None,
            EMBEDDING_PROVIDER="mock",
        )


def test_public_status_does_not_leak_secrets():
    """Ensure public diagnostics status contains no secrets or API keys."""
    settings = Settings(
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="mock",
        OPENAI_API_KEY="sk-secret-12345",
        LANGCHAIN_API_KEY="lsv2-secret-9999",
    )
    status = settings.get_public_status()
    status_str = str(status)
    assert "sk-secret" not in status_str
    assert "lsv2-secret" not in status_str
    assert "openai_api_key" not in status
