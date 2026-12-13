"""Shared pytest configuration and storage isolation protecting real application data."""

import os
import tempfile
from pathlib import Path
import pytest

from app.config import reset_settings
from app.services.embeddings import reset_embeddings_cache
from app.services.hybrid_retrieval import reset_bm25_manager
from app.services.reranker import reset_reranker_cache
from app.services.vector_store import reset_vector_store_manager
import app.services.telemetry as telemetry_mod

TEST_ACCESS_TOKEN = "pytest-local-access-token-32bytes-ok"


@pytest.fixture(scope="session", autouse=True)
def isolate_test_storage():
    """Redirect ChromaDB, uploads, evaluation outputs, and audit logs to temp dirs during pytest."""
    with tempfile.TemporaryDirectory(prefix="rag_pytest_", ignore_cleanup_errors=True) as root:
        root_path = Path(root)
        prev_env = {
            k: os.environ.get(k)
            for k in (
                "APP_ENV",
                "UPLOAD_DIR",
                "CHROMA_PERSIST_DIR",
                "CHROMA_COLLECTION_NAME",
                "EVALUATION_RESULTS_DIR",
                "APP_ACCESS_TOKEN",
                "AUTH_ENABLED",
                "LLM_PROVIDER",
                "EMBEDDING_PROVIDER",
                "EMBEDDING_MODEL",
                "EMBEDDING_DIM",
                "RERANKER_PROVIDER",
                "RERANKER_MODEL",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            )
        }
        prev_audit = telemetry_mod.AUDIT_LOG_FILE

        os.environ["APP_ENV"] = "test"
        os.environ["UPLOAD_DIR"] = str(root_path / "uploads")
        os.environ["CHROMA_PERSIST_DIR"] = str(root_path / "chroma")
        os.environ["CHROMA_COLLECTION_NAME"] = "pytest_rag_documents"
        os.environ["EVALUATION_RESULTS_DIR"] = str(root_path / "eval_results")
        os.environ["AUTH_ENABLED"] = "true"
        os.environ["APP_ACCESS_TOKEN"] = TEST_ACCESS_TOKEN
        os.environ["LLM_PROVIDER"] = "mock"
        os.environ["EMBEDDING_PROVIDER"] = "sentence-transformers"
        os.environ["EMBEDDING_MODEL"] = "sentence-transformers/all-MiniLM-L6-v2"
        os.environ["EMBEDDING_DIM"] = "384"
        os.environ["RERANKER_PROVIDER"] = "cross-encoder"
        os.environ["RERANKER_MODEL"] = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        telemetry_mod.AUDIT_LOG_FILE = root_path / "telemetry" / "query_audit.jsonl"

        reset_settings()
        reset_vector_store_manager()
        reset_bm25_manager()
        reset_embeddings_cache()
        reset_reranker_cache()

        yield root_path

        telemetry_mod.AUDIT_LOG_FILE = prev_audit
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        reset_settings()
        reset_vector_store_manager()
        reset_bm25_manager()
        reset_embeddings_cache()
        reset_reranker_cache()


@pytest.fixture
def auth_headers() -> dict:
    """Valid Bearer token header for authenticated API tests."""
    return {"Authorization": f"Bearer {TEST_ACCESS_TOKEN}"}
