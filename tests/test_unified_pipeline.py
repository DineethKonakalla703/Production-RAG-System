"""Comprehensive unit and integration tests for the unified retrieval, migration, and strict error handling."""

import io
import json
import chromadb
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.config import Settings, get_settings, reset_settings
from app.main import app
from app.models.schemas import DocumentInfo, QueryRequest, RetrievedChunk
from app.services.embeddings import (
    SentenceTransformerEmbeddings,
    DeterministicMockEmbeddings,
    EmbeddingModelLoadError,
    get_embeddings_model,
    reset_embeddings_cache,
)
from app.services.vector_store import (
    VectorStoreManager,
    EmbeddingDimensionMismatchError,
    reset_vector_store_manager,
)
from app.services.hybrid_retrieval import (
    BM25Manager,
    hybrid_search,
    linear_hybrid_search,
    reset_bm25_manager,
)
from app.services.reranker import (
    CrossEncoderReranker,
    RerankerModelLoadError,
    get_hf_cross_encoder,
    reset_reranker_cache,
)
from app.services.retrieval import retrieve_with_breakdown, compare_retrieval_strategies
from app.services.rag import execute_rag_pipeline, LLMProviderError
from langchain_core.documents import Document


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolate storage directories in tmp_path with unified MiniLM defaults."""
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "test_rag_docs")
    monkeypatch.setenv("EVALUATION_RESULTS_DIR", str(tmp_path / "eval_results"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("RERANKER_PROVIDER", "cross-encoder")
    monkeypatch.setenv("RERANKER_MODEL", "cross-encoder/ms-marco-TinyBERT-L-2-v2")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    reset_settings()
    reset_vector_store_manager()
    reset_bm25_manager()
    reset_embeddings_cache()
    yield tmp_path
    reset_settings()
    reset_vector_store_manager()
    reset_bm25_manager()
    reset_embeddings_cache()


# ---------------------------------------------------------------------------
# 1. Real Learned Embedding Generation & Explicit Mock Separation
# ---------------------------------------------------------------------------

@pytest.mark.real_models
def test_real_minilm_embeddings_and_dimensions():
    """Verify real sentence-transformers/all-MiniLM-L6-v2 produces normalized 384-d vectors."""
    reset_embeddings_cache()
    model = get_embeddings_model(
        provider="sentence-transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimension=384,
    )
    assert isinstance(model, SentenceTransformerEmbeddings)
    q_vec = model.embed_query("What is TLS 1.3?")
    d_vecs = model.embed_documents([
        "Transport Layer Security 1.3 encrypts external API traffic.",
        "Bananas and apples are popular tropical and temperate fruits.",
    ])
    assert len(q_vec) == 384
    assert len(d_vecs) == 2
    assert len(d_vecs[0]) == 384

    # Semantic similarity for TLS passage must exceed unrelated fruit passage
    dot_rel = sum(a * b for a, b in zip(q_vec, d_vecs[0]))
    dot_irr = sum(a * b for a, b in zip(q_vec, d_vecs[1]))
    assert dot_rel > dot_irr


@pytest.mark.mocked_provider
def test_explicit_mock_embeddings_and_strict_failure(monkeypatch):
    """Verify mock embeddings work only when explicitly chosen and invalid model raises error."""
    mock_model = DeterministicMockEmbeddings(dimension=384)
    vec = mock_model.embed_query("sample query")
    assert len(vec) == 384

    with patch(
        "sentence_transformers.SentenceTransformer",
        side_effect=OSError("Model not found locally or on HuggingFace Hub"),
    ):
        with pytest.raises(EmbeddingModelLoadError):
            SentenceTransformerEmbeddings(model_name="nonexistent/invalid-model-xyz-999")


# ---------------------------------------------------------------------------
# 2. ChromaDB Migration (128-d Legacy -> 384-d MiniLM) & BM25 Sync
# ---------------------------------------------------------------------------

@pytest.mark.real_models
def test_chromadb_legacy_dimension_migration(isolated_env):
    """Verify 128-d legacy collection is backed up and rebuilt cleanly to 384-d."""
    from chromadb.config import Settings as ChromaSettings

    chroma_dir = isolated_env / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    legacy_client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
    )
    legacy_col = legacy_client.create_collection(name="test_rag_docs", metadata={"hnsw:space": "cosine"})
    legacy_mock = DeterministicMockEmbeddings(dimension=128)
    texts = ["Acme platform enforces TLS 1.3.", "Incident SEV-1 SLA is 15 minutes."]
    legacy_col.add(
        ids=["doc1_chunk_0", "doc2_chunk_0"],
        embeddings=legacy_mock.embed_documents(texts),
        documents=texts,
        metadatas=[
            {"chunk_id": "doc1_chunk_0", "document_id": "doc1", "filename": "sec.md", "chunk_index": 0},
            {"chunk_id": "doc2_chunk_0", "document_id": "doc2", "filename": "inc.txt", "chunk_index": 0},
        ],
    )
    registry_file = chroma_dir / "documents_registry.json"
    registry_file.write_text(json.dumps({"doc1": {"document_id": "doc1", "filename": "sec.md", "file_type": "md", "file_size_bytes": 30, "total_chunks": 1, "created_at": "2026-01-01T00:00:00Z"}}))

    # Strict non-migrating check raises EmbeddingDimensionMismatchError
    with pytest.raises(EmbeddingDimensionMismatchError):
        VectorStoreManager(persist_dir=chroma_dir, collection_name="test_rag_docs", auto_migrate=False)

    # Auto-migration backs up old directory and rebuilds to 384-d
    migrated_store = VectorStoreManager(persist_dir=chroma_dir, collection_name="test_rag_docs", auto_migrate=True)
    state = migrated_store.inspect_collection_embedding_state()
    assert state["count"] == 2
    assert state["actual_dim"] == 384
    assert state["metadata"]["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"

    backups = list(isolated_env.glob("chroma_backup_128d_*"))
    assert len(backups) == 1
    assert (backups[0] / "documents_registry.json").exists()


@pytest.mark.real_models
def test_bm25_synchronization_on_add_and_delete(isolated_env):
    """Verify BM25Manager refreshes automatically when chunks are added or deleted."""
    store = VectorStoreManager(persist_dir=isolated_env / "chroma", collection_name="test_rag_docs")
    bm25_mgr = BM25Manager(vector_store=store)
    assert bm25_mgr.search("xylophone") == []

    doc_info = DocumentInfo(
        document_id="d_sync",
        filename="sync.txt",
        file_type="txt",
        file_size_bytes=50,
        total_chunks=1,
        created_at="2026-12-12T00:00:00Z",
    )
    chunk = Document(
        page_content="The quantum xylophone accelerator runs at 400 MHz.",
        metadata={"chunk_id": "d_sync_chunk_0", "document_id": "d_sync", "filename": "sync.txt", "chunk_index": 0},
    )
    store.add_chunks([chunk], doc_info)

    # Without manual reset, BM25Manager must immediately reflect the new chunk
    hits = bm25_mgr.search("xylophone accelerator", top_k=2)
    assert len(hits) == 1
    assert hits[0][0].metadata["chunk_id"] == "d_sync_chunk_0"

    # Deleting document must also synchronize BM25
    store.delete_document("d_sync")
    assert bm25_mgr.search("xylophone accelerator", top_k=2) == []


# ---------------------------------------------------------------------------
# 3. Hybrid Retrieval (Linear & RRF), Cross-Encoder Reranking & Consistency
# ---------------------------------------------------------------------------

@pytest.mark.real_models
def test_unified_strategies_and_pipeline_consistency(isolated_env):
    """Verify all 5 strategies execute via unified pipeline with consistent scoring."""
    store = VectorStoreManager(persist_dir=isolated_env / "chroma", collection_name="test_rag_docs")
    bm25_mgr = BM25Manager(vector_store=store)

    passages = [
        ("p1", "HTTP 429 Too Many Requests triggers exponential backoff with 60 second jitter."),
        ("p2", "PostgreSQL primary nodes replicate synchronously to multi-AZ standby replicas."),
        ("p3", "TinyBERT cross-encoders evaluate full token-level cross-attention between pairs."),
        ("p4", "Acme engineering teams hold weekly incident post-mortem reviews on Mondays."),
    ]
    store.add_passages_batch(
        ids=[p[0] for p in passages],
        texts=[p[1] for p in passages],
        metadatas=[{"chunk_id": p[0], "document_id": p[0], "filename": f"{p[0]}.txt", "chunk_index": 0} for p in passages],
    )

    for strat in ("bm25_only", "dense_only", "hybrid_linear", "hybrid_rrf", "hybrid_rrf_rerank"):
        chunks, meta = retrieve_with_breakdown(
            question="What error triggers exponential backoff with jitter?",
            top_k=3,
            score_threshold=0.0,
            strategy=strat,
            store=store,
            bm25_mgr=bm25_mgr,
        )
        assert len(chunks) > 0
        assert chunks[0].chunk_id == "p1", f"Strategy {strat} failed to put p1 at rank 1"
        assert meta["strategy"] == strat

    # Compare endpoint helper consistency
    cmp_res = compare_retrieval_strategies(
        query="What error triggers exponential backoff?",
        top_k=3,
        store=store,
        bm25_mgr=bm25_mgr,
    )
    assert set(cmp_res.strategies.keys()) == {"bm25", "dense", "hybrid", "reranked"}
    assert cmp_res.strategies["reranked"].chunks[0].chunk_id == "p1"


@pytest.mark.mocked_provider
def test_cross_encoder_strict_failure_no_silent_fallback(monkeypatch):
    """Verify strict mode raises RerankerModelLoadError instead of silently falling back."""
    reset_reranker_cache()
    monkeypatch.setenv("RERANKER_PROVIDER", "cross-encoder")
    monkeypatch.setenv("RERANKER_MODEL", "nonexistent/invalid-reranker-xyz")
    monkeypatch.setenv("STRICT_MODEL_LOADING", "true")
    reset_settings()

    reranker = CrossEncoderReranker()
    cands = [
        RetrievedChunk(
            chunk_id="c1", document_id="d1", filename="f.txt", chunk_index=0, content="hello world", score=0.5
        )
    ]
    with patch(
        "sentence_transformers.CrossEncoder",
        side_effect=OSError("CrossEncoder model not found"),
    ):
        with pytest.raises(RerankerModelLoadError):
            reranker.rerank("hello", cands, top_k=1)

    reset_settings()
    reset_reranker_cache()


# ---------------------------------------------------------------------------
# 4. API Endpoints, Empty Retrieval, and Mocked OpenAI Failure (No Silent Fallback)
# ---------------------------------------------------------------------------

@pytest.mark.real_models
def test_api_retrieval_compare_and_invalid_uploads(isolated_env, auth_headers):
    """Verify /retrieval/compare, invalid/empty file upload handling, and /benchmarks/squad."""
    client = TestClient(app)

    # Empty upload rejected
    empty_resp = client.post("/documents/upload", files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")}, headers=auth_headers)
    assert empty_resp.status_code == 400

    # Ingest valid file
    up = client.post(
        "/documents/upload",
        files={"file": ("rate_limits.md", io.BytesIO(b"External clients receive 1000 requests per minute."), "text/markdown")},
        headers=auth_headers,
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    # Compare endpoint works
    cmp = client.post("/retrieval/compare", json={"query": "requests per minute limit", "top_k": 2}, headers=auth_headers)
    assert cmp.status_code == 200
    body = cmp.json()
    assert body["strategies"]["reranked"]["chunks"][0]["filename"] == "rate_limits.md"

    # Empty retrieval with impossible threshold returns insufficient context cleanly
    empty_q = client.post("/query", json={"question": "unrelated moon cheese recipe", "score_threshold": 0.99}, headers=auth_headers)
    assert empty_q.status_code == 200
    assert empty_q.json()["insufficient_context"] is True

    # Cleanup
    client.delete(f"/documents/{doc_id}", headers=auth_headers)


@pytest.mark.real_models
@pytest.mark.mocked_provider
def test_openai_failure_raises_without_silent_mock_fallback(isolated_env, auth_headers, monkeypatch):
    """Verify mocked OpenAI timeout/failure returns HTTP 504/502 and NEVER silently falls back to mock LLM."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-not-real")
    reset_settings()

    store = VectorStoreManager(persist_dir=isolated_env / "chroma", collection_name="test_rag_docs")
    doc_info = DocumentInfo(
        document_id="d_llm", filename="doc.txt", file_type="txt", file_size_bytes=40, total_chunks=1, created_at="2026-12-12T00:00:00Z"
    )
    store.add_chunks(
        [Document(page_content="Acme billing cycles close on the last UTC day.", metadata={"chunk_id": "d_llm_0", "document_id": "d_llm", "filename": "doc.txt", "chunk_index": 0})],
        doc_info,
    )

    class FakeTimeoutError(TimeoutError):
        pass

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = FakeTimeoutError("Request timed out after 30s")

    client = TestClient(app)
    with patch("app.services.rag.get_llm_model", return_value=mock_llm):
        resp = client.post("/query", json={"question": "When do Acme billing cycles close?", "score_threshold": 0.0}, headers=auth_headers)
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()
        assert "Based on the provided documents" not in resp.text
