"""Regression tests for M1 (safe document replacement) and M2 (embedding identity & recoverable migration)."""

import json
import pytest
import chromadb
from chromadb.config import Settings as ChromaSettings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from langchain_core.documents import Document

from app.config import reset_settings
from app.models.schemas import DocumentInfo
from app.services.embeddings import (
    DeterministicMockEmbeddings,
    get_active_embedding_identity,
    reset_embeddings_cache,
)
from app.services.hybrid_retrieval import BM25Manager, reset_bm25_manager
from app.services.ingestion import ingest_document_content
from app.services.vector_store import (
    EmbeddingDimensionMismatchError,
    EmbeddingIdentityMismatchError,
    UnsafeRollbackError,
    VectorStoreManager,
    reset_vector_store_manager,
)


@pytest.fixture
def mock_store_env(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "test_m1_m2")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-a")
    reset_settings()
    reset_embeddings_cache()
    reset_vector_store_manager()
    reset_bm25_manager()
    yield tmp_path
    reset_settings()
    reset_embeddings_cache()
    reset_vector_store_manager()
    reset_bm25_manager()


def _make_info(doc_id: str, filename: str, total_chunks: int = 1) -> DocumentInfo:
    return DocumentInfo(
        document_id=doc_id,
        filename=filename,
        file_type="txt",
        file_size_bytes=64,
        total_chunks=total_chunks,
        created_at="2026-12-13T00:00:00Z",
    )


# ---------------------------------------------------------------------------
# M1: Safe Document Replacement Lifecycle (All 8 Cases)
# ---------------------------------------------------------------------------


@pytest.mark.mocked_provider
def test_m1_successful_replacement_and_bm25_dense_consistency(mock_store_env):
    from app.services.vector_store import get_vector_store_manager

    r1 = ingest_document_content(b"Original alpha protocol uses port 8080.", "protocol.txt")
    singleton = get_vector_store_manager()
    bm25_s = BM25Manager(vector_store=singleton)
    assert "alpha" in singleton.similarity_search_with_score("alpha protocol", top_k=1)[0][0].page_content.lower()
    assert "alpha" in bm25_s.search("alpha", top_k=1)[0][0].page_content.lower()

    r2 = ingest_document_content(b"Updated omega protocol uses port 9443.", "protocol.txt")
    assert r2.document_id != r1.document_id
    assert len(singleton.list_documents()) == 1
    assert singleton.count_chunks() == 1
    assert bm25_s.search("alpha", top_k=2) == []
    assert "omega" in bm25_s.search("omega", top_k=2)[0][0].page_content.lower()
    assert "omega" in singleton.similarity_search_with_score("omega protocol", top_k=1)[0][0].page_content.lower()


@pytest.mark.mocked_provider
def test_m1_embedding_failure_preserves_original_document(mock_store_env):
    store = VectorStoreManager(persist_dir=mock_store_env / "chroma", collection_name="m1_emb_fail")
    bm25 = BM25Manager(vector_store=store)
    store.add_chunks(
        [Document(page_content="Critical baseline continuity policy v1.", metadata={"chunk_id": "c1", "chunk_index": 0})],
        _make_info("doc_v1", "continuity.txt"),
    )

    class BrokenEmbedder:
        def embed_documents(self, texts):
            raise RuntimeError("Embedding provider failure")

    with patch("app.services.vector_store.get_embeddings_model", return_value=BrokenEmbedder()):
        with pytest.raises(RuntimeError, match="Embedding provider failure"):
            store.add_chunks(
                [Document(page_content="Corrupted replacement v2.", metadata={"chunk_id": "c2", "chunk_index": 0})],
                _make_info("doc_v2", "continuity.txt"),
            )

    # Original document, chunk count, dense retrieval, and BM25 must stay intact
    assert store.count_chunks() == 1
    assert len(store.list_documents()) == 1
    assert store.list_documents()[0].document_id == "doc_v1"
    assert "continuity policy v1" in store.similarity_search_with_score("continuity policy", top_k=1)[0][0].page_content
    assert "continuity policy v1" in bm25.search("continuity", top_k=1)[0][0].page_content


@pytest.mark.mocked_provider
def test_m1_parsing_failure_on_reupload_preserves_original(mock_store_env):
    from app.services.vector_store import get_vector_store_manager

    ingest_document_content(b"Original valid quarterly financial memo.", "memo.txt")
    store = get_vector_store_manager()
    bm25 = BM25Manager(vector_store=store)
    assert store.count_chunks() == 1

    with pytest.raises(ValueError):
        ingest_document_content(b"   \n\t   ", "memo.txt")

    assert store.count_chunks() == 1
    assert len(store.list_documents()) == 1
    assert "quarterly financial memo" in bm25.search("quarterly financial", top_k=1)[0][0].page_content


@pytest.mark.mocked_provider
def test_m1_partial_indexing_failure_rolls_back_staged_chunks(mock_store_env):
    store = VectorStoreManager(persist_dir=mock_store_env / "chroma", collection_name="m1_partial")
    bm25 = BM25Manager(vector_store=store)
    store.add_chunks(
        [Document(page_content="Original v1 active document clause.", metadata={"chunk_id": "o1", "chunk_index": 0})],
        _make_info("orig_1", "terms.txt"),
    )

    real_upsert = store.collection.upsert
    call_count = {"n": 0}

    def failing_second_batch_upsert(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("Simulated mid-batch Chroma write failure")
        return real_upsert(*args, **kwargs)

    new_docs = [
        Document(page_content=f"New v2 replacement chunk {i}", metadata={"chunk_id": f"n_{i}", "chunk_index": i})
        for i in range(4)
    ]
    with patch.object(store.collection, "upsert", side_effect=failing_second_batch_upsert):
        with pytest.raises(RuntimeError, match="Simulated mid-batch"):
            store.add_chunks(new_docs, _make_info("new_2", "terms.txt", total_chunks=4), batch_size=2)

    # Zero partial v2 chunks may survive; v1 remains retrievable
    assert store.count_chunks() == 1
    assert store.list_documents()[0].document_id == "orig_1"
    dense_hits = store.similarity_search_with_score("replacement chunk", top_k=5)
    assert all("v2 replacement" not in d.page_content for d, _ in dense_hits)
    assert bm25.search("replacement", top_k=5) == []
    assert "Original v1" in bm25.search("clause", top_k=1)[0][0].page_content


@pytest.mark.mocked_provider
def test_m1_duplicate_identical_upload_and_concurrent_replace_delete(mock_store_env):
    store = VectorStoreManager(persist_dir=mock_store_env / "chroma", collection_name="m1_conc")
    bm25 = BM25Manager(vector_store=store)

    info = _make_info("same_doc", "shared.txt")
    doc = Document(page_content="Shared baseline document text.", metadata={"chunk_id": "s_0", "chunk_index": 0})
    store.add_chunks([doc], info)
    # Duplicate re-upload of identical doc_id
    store.add_chunks([doc], info)
    assert store.count_chunks() == 1
    assert len(store.list_documents()) == 1

    # Concurrent replacements
    def do_replace(idx: int):
        new_doc = Document(page_content=f"Concurrent body version {idx}.", metadata={"chunk_id": f"c_{idx}", "chunk_index": 0})
        store.add_chunks([new_doc], _make_info(f"doc_v_{idx}", "shared.txt"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(do_replace, range(6)))

    assert store.count_chunks() == 1
    assert len(store.list_documents()) == 1
    active_doc = store.list_documents()[0]
    assert len(bm25.search("Concurrent body", top_k=5)) == 1

    # Concurrent delete + replacement finishes cleanly in valid state
    def do_delete():
        store.delete_document(active_doc.document_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(do_replace, 99)
        f2 = pool.submit(do_delete)
        f1.result()
        f2.result()

    assert store.count_chunks() == len(store.list_documents())


# ---------------------------------------------------------------------------
# M2: Full Embedding Identity & Recoverable Migration (All 10 Cases)
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_singletons():
    yield
    reset_settings()
    reset_embeddings_cache()
    reset_vector_store_manager()
    reset_bm25_manager()


@pytest.mark.real_models
def test_m2_mock_to_minilm_and_same_dim_incompatible_detection(tmp_path, monkeypatch, clean_singletons):
    """Detect mock -> MiniLM change even when both produce 384-d vectors, then migrate cleanly."""
    chroma_dir = tmp_path / "chroma_m2"
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    reset_settings()
    reset_embeddings_cache()

    mock_store = VectorStoreManager(persist_dir=chroma_dir, collection_name="docs_m2", auto_migrate=False)
    mock_store.add_chunks(
        [Document(page_content="Disaster recovery RTO target is 30 minutes.", metadata={"chunk_id": "m_0", "chunk_index": 0})],
        _make_info("doc_rto", "dr.txt"),
    )
    meta = mock_store.inspect_collection_embedding_state()["metadata"]
    assert meta["embedding_execution_mode"] == "mock"
    assert meta["embedding_implementation_type"] == "DeterministicMockEmbeddings"

    # Switch to real MiniLM (still 384-d!)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    reset_settings()
    reset_embeddings_cache()

    # Incompatible same-dimension query/startup must be rejected when auto_migrate=False
    with pytest.raises(EmbeddingIdentityMismatchError):
        VectorStoreManager(persist_dir=chroma_dir, collection_name="docs_m2", auto_migrate=False)
    with pytest.raises(EmbeddingIdentityMismatchError):
        mock_store.similarity_search_with_score("RTO target", top_k=1)

    # Controlled migration succeeds while retaining previous collection for rollback
    migrated = VectorStoreManager(persist_dir=chroma_dir, collection_name="docs_m2", auto_migrate=True)
    state = migrated.inspect_collection_embedding_state()
    assert state["count"] == 1
    assert state["actual_dim"] == 384
    assert state["metadata"]["embedding_execution_mode"] == "real"
    assert state["previous_collection"] == "docs_m2"
    assert state["collection_name"].startswith("docs_m2__v")

    # Retrieval works after successful migration
    hits = migrated.similarity_search_with_score("disaster recovery RTO", top_k=1)
    assert len(hits) == 1
    assert "30 minutes" in hits[0][0].page_content
    assert hits[0][0].metadata["document_id"] == "doc_rto"


@pytest.mark.mocked_provider
def test_m2_revision_change_failure_interruption_and_rollback(tmp_path, monkeypatch, clean_singletons):
    """Test model revision change, migration failure preservation, crash recovery, and rollback."""
    chroma_dir = tmp_path / "chroma_rev"
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-1")
    reset_settings()
    reset_embeddings_cache()

    store = VectorStoreManager(persist_dir=chroma_dir, collection_name="rev_col", auto_migrate=False)
    bm25 = BM25Manager(vector_store=store)
    store.add_chunks(
        [Document(page_content="TLS 1.3 cipher suite documentation.", metadata={"chunk_id": "t1", "chunk_index": 0})],
        _make_info("doc_tls", "tls.md"),
    )

    # Revision change triggers identity mismatch
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-2")
    reset_settings()
    reset_embeddings_cache()
    with pytest.raises(EmbeddingIdentityMismatchError, match="embedding_model_revision"):
        VectorStoreManager(persist_dir=chroma_dir, collection_name="rev_col", auto_migrate=False)

    # Failed migration preserves source collection & pointer intact
    class FailMigEmb:
        def embed_documents(self, texts):
            raise RuntimeError("Simulated migration embed failure")

    with patch("app.services.vector_store.get_embeddings_model", return_value=FailMigEmb()):
        with pytest.raises(RuntimeError, match="Simulated migration embed failure"):
            store.migrate_collection_embeddings(backup_tag="failtest")

    state_after_fail = store.inspect_collection_embedding_state()
    assert state_after_fail["collection_name"] == "rev_col"
    assert state_after_fail["count"] == 1
    assert state_after_fail["migration_state"]["status"] == "failed"

    # Successful migration to rev-2
    res = store.migrate_collection_embeddings(backup_tag="rev2")
    assert res["migrated_chunks"] == 1
    assert res["previous_collection"] == "rev_col"
    new_col_name = res["active_collection"]
    assert len(bm25.search("TLS cipher", top_k=1)) == 1

    # Rollback switches active pointer back to rev_col cleanly and re-syncs BM25
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-1")
    reset_settings()
    rb = store.rollback_migration()
    assert rb["active_collection"] == "rev_col"
    assert store.collection_name == "rev_col"
    assert store.count_chunks() == 1
    assert len(bm25.search("TLS cipher", top_k=1)) == 1

    # Simulated interrupted migration (crash before pointer switch) recovers on restart
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True))
    client.get_or_create_collection(name="rev_col__v2_crashed")
    state_json = json.loads((chroma_dir / "rev_col__state.json").read_text(encoding="utf-8"))
    state_json["migration"] = {
        "status": "in_progress",
        "source_collection": "rev_col",
        "target_collection": "rev_col__v2_crashed",
        "started_at": "2026-12-13T00:00:00Z",
        "completed_at": None,
        "error": None,
    }
    (chroma_dir / "rev_col__state.json").write_text(json.dumps(state_json), encoding="utf-8")

    restarted = VectorStoreManager(persist_dir=chroma_dir, collection_name="rev_col", auto_migrate=False)
    assert restarted.collection_name == "rev_col"
    assert restarted.count_chunks() == 1
    assert restarted.inspect_collection_embedding_state()["migration_state"]["status"] == "recovered_aborted"
    existing_names = {c.name for c in restarted.client.list_collections()}
    assert "rev_col__v2_crashed" not in existing_names
    assert new_col_name in existing_names


# ---------------------------------------------------------------------------
# D6a: Fault-Injected Promotion/Registry/Retirement & Crash Recovery Tests
# ---------------------------------------------------------------------------


@pytest.mark.mocked_provider
def test_d6a_fault_injection_promotion_registry_and_retirement_stages(mock_store_env):
    """Inject faults in promotion, registry save, and old-chunk retirement; verify single visible version."""
    store = VectorStoreManager(persist_dir=mock_store_env / "chroma_d6a", collection_name="d6a_col")
    bm25 = BM25Manager(vector_store=store)
    store.add_chunks(
        [Document(page_content="Original v1 active clause only.", metadata={"chunk_id": "v1_0", "chunk_index": 0})],
        _make_info("doc_v1", "policy.txt"),
    )

    # 1. Failure during promotion (`collection.update` fails)
    with patch.object(store.collection, "update", side_effect=RuntimeError("Promotion update fault")):
        with pytest.raises(RuntimeError, match="Promotion update fault"):
            store.add_chunks(
                [Document(page_content="New v2 failing promotion.", metadata={"chunk_id": "v2_0", "chunk_index": 0})],
                _make_info("doc_v2", "policy.txt"),
            )
    assert store.count_chunks() == 1
    assert [d.document_id for d in store.list_documents()] == ["doc_v1"]
    assert bm25.search("failing promotion", top_k=3) == []
    assert "v1 active" in bm25.search("active clause", top_k=1)[0][0].page_content

    # 2. Failure during registry save BEFORE commit (`_save_registry` fails; old chunks still intact!)
    with patch.object(store, "_save_registry", side_effect=OSError("Disk full on registry write")):
        with pytest.raises(OSError, match="Disk full"):
            store.add_chunks(
                [Document(page_content="New v2 failing registry write.", metadata={"chunk_id": "v2_reg", "chunk_index": 0})],
                _make_info("doc_v2", "policy.txt"),
            )
    assert store.count_chunks() == 1
    assert [d.document_id for d in store.list_documents()] == ["doc_v1"]
    assert bm25.search("registry write", top_k=3) == []
    assert "v1 active" in bm25.search("active clause", top_k=1)[0][0].page_content

    # 3. Failure during registry save PLUS compensating delete failure -> rollback_cleanup_pending journal, ONLY v1 visible!
    with patch.object(store, "_save_registry", side_effect=OSError("Disk full")):
        with patch.object(store.collection, "delete", side_effect=RuntimeError("Cleanup delete blocked")):
            with pytest.raises(OSError, match="Disk full"):
                store.add_chunks(
                    [Document(page_content="Orphaned promoted v2 pending cleanup.", metadata={"chunk_id": "v2_pend", "chunk_index": 0})],
                    _make_info("doc_v2_p", "policy.txt"),
                )
    assert [d.document_id for d in store.list_documents()] == ["doc_v1"]
    assert store.count_chunks() == 1
    assert bm25.search("pending cleanup", top_k=3) == []
    restarted_rollback = VectorStoreManager(persist_dir=mock_store_env / "chroma_d6a", collection_name="d6a_col")
    assert restarted_rollback.collection.count() == 1
    assert [d.document_id for d in restarted_rollback.list_documents()] == ["doc_v1"]

    # 4. Exact D6a fault: failure during old-chunk retirement AFTER promotion + registry commit
    bm25_after = BM25Manager(vector_store=restarted_rollback)
    with patch.object(restarted_rollback.collection, "delete", side_effect=RuntimeError("Retire delete fault")):
        written = restarted_rollback.add_chunks(
            [Document(page_content="Committed v2 active clause after retire fault.", metadata={"chunk_id": "v2_ret", "chunk_index": 0})],
            _make_info("doc_v2", "policy.txt"),
        )
    assert written == 1
    # Exactly ONE logical version (`doc_v2`) is visible even though old physical v1 chunk wasn't deleted yet!
    assert [d.document_id for d in restarted_rollback.list_documents()] == ["doc_v2"]
    assert restarted_rollback.count_chunks() == 1
    assert bm25_after.search("Original v1", top_k=3) == []
    assert "Committed v2" in bm25_after.search("retire fault", top_k=1)[0][0].page_content
    assert all("Committed v2" in d.page_content for d, _ in restarted_rollback.similarity_search_with_score("policy", top_k=5))

    # Restarting executes pending `committed_retire_pending` journal and deletes orphaned physical v1 chunks
    restarted_clean = VectorStoreManager(persist_dir=mock_store_env / "chroma_d6a", collection_name="d6a_col")
    assert restarted_clean.collection.count() == 1
    assert [d.document_id for d in restarted_clean.list_documents()] == ["doc_v2"]


@pytest.mark.mocked_provider
def test_d6a_restart_recovery_mid_commit_and_delete_all_versions(mock_store_env):
    """Verify journal recovery when crash occurs before vs after old-chunk retirement and delete cleans all."""
    chroma_dir = mock_store_env / "chroma_d6a_rec"
    store = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6a_rec")
    bm25 = BM25Manager(vector_store=store)
    store.add_chunks(
        [Document(page_content="Old v1 retention policy.", metadata={"chunk_id": "v1_0", "chunk_index": 0})],
        _make_info("doc_v1", "retention.txt"),
    )

    # Simulate physical stale v2 chunk + crash in `committed_retire_pending`
    old_id = store.collection.get(include=[])["ids"][0]
    from app.services.embeddings import get_embeddings_model
    v2_emb = get_embeddings_model().embed_documents(["New v2 retention policy."])
    v2_chroma_id = "doc_v2__v_ver2abc__chunk_0"
    v2_rec = _make_info("doc_v2", "retention.txt").model_dump()
    v2_rec["doc_version"] = "ver2abc"
    store.collection.upsert(
        ids=[v2_chroma_id],
        embeddings=v2_emb,
        documents=["New v2 retention policy."],
        metadatas=[{
            "chunk_id": "doc_v2_chunk_0",
            "document_id": "doc_v2",
            "filename": "retention.txt",
            "chunk_index": 0,
            "total_chunks": 1,
            "start_char": 0,
            "end_char": 24,
            "doc_version": "ver2abc",
            "chunk_status": "active",
        }],
    )
    store._save_op_journal({
        "status": "committed_retire_pending",
        "new_doc_id": "doc_v2",
        "new_version": "ver2abc",
        "new_filename": "retention.txt",
        "new_record": v2_rec,
        "staged_chroma_ids": [v2_chroma_id],
        "old_doc_ids": ["doc_v1"],
        "old_chroma_ids": [old_id],
        "old_records": {"doc_v1": store._registry["doc_v1"]},
    })

    recovered = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6a_rec")
    # Journal recovery must be idempotent on repeated invocations
    recovered._recover_interrupted_replacement_if_needed()
    bm25_rec = BM25Manager(vector_store=recovered)
    assert recovered.collection.count() == 1
    assert [d.document_id for d in recovered.list_documents()] == ["doc_v2"]
    assert "New v2" in bm25_rec.search("retention", top_k=2)[0][0].page_content

    # Register an unrelated distinct document sharing the same filename directly to verify delete isolation
    unrelated_emb = get_embeddings_model().embed_documents(["Unrelated separate clause sharing filename."])
    recovered.collection.upsert(
        ids=["doc_unrelated__chunk_0"],
        embeddings=unrelated_emb,
        documents=["Unrelated separate clause sharing filename."],
        metadatas=[{
            "chunk_id": "doc_unrelated_chunk_0",
            "document_id": "doc_unrelated",
            "filename": "retention.txt",
            "chunk_index": 0,
            "total_chunks": 1,
            "start_char": 0,
            "end_char": 44,
            "doc_version": "unrel1",
            "chunk_status": "active",
        }],
    )
    unrel_info = _make_info("doc_unrelated", "retention.txt").model_dump()
    unrel_info["doc_version"] = "unrel1"
    recovered._registry["doc_unrelated"] = unrel_info
    recovered._save_registry(strict=True)

    # Delete removes doc_v2 without deleting unrelated doc_unrelated sharing the same filename
    ok, deleted = recovered.delete_document("doc_v2")
    assert ok and deleted == 1
    assert [d.document_id for d in recovered.list_documents()] == ["doc_unrelated"]
    assert bm25_rec.search("New v2", top_k=2) == []
    assert len(bm25_rec.search("Unrelated separate clause", top_k=2)) == 1


# ---------------------------------------------------------------------------
# D6b: Safe Migration Rollback, Registry Sync, Pinning & CLI Tests
# ---------------------------------------------------------------------------


@pytest.mark.mocked_provider
def test_d6b_rollback_registry_pinning_newer_doc_refusal_and_cli(tmp_path, monkeypatch, clean_singletons):
    """Verify D6b rollback restores registry, suppresses auto-remigration, protects newer docs, and works via CLI."""
    from scripts.manage_migration import main as migration_cli

    chroma_dir = tmp_path / "chroma_d6b"
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-1")
    reset_settings()
    reset_embeddings_cache()

    s1 = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", auto_migrate=False)
    s1.add_chunks(
        [Document(page_content="Baseline pre-migration document A.", metadata={"chunk_id": "a0", "chunk_index": 0})],
        _make_info("doc_a", "a.txt"),
    )

    # Migrate rev-1 -> rev-2
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-2")
    reset_settings()
    s2 = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", auto_migrate=True)
    migrated_name = s2.collection_name
    assert migrated_name.startswith("d6b_col__v2_")

    # Add doc B post-migration under rev-2
    s2.add_chunks(
        [Document(page_content="Post-migration document B added under rev-2.", metadata={"chunk_id": "b0", "chunk_index": 0})],
        _make_info("doc_b", "b.txt"),
    )
    assert len(s2.list_documents()) == 2

    # Attempting rollback while env is still rev-2 MUST explicitly refuse (doc B cannot be embedded for rev-1 without matching env!)
    with pytest.raises(UnsafeRollbackError, match="post-migration document"):
        s2.rollback_migration()
    assert migration_cli(["rollback", "--persist-dir", str(chroma_dir), "--collection", "d6b_col"]) == 1

    # Switch active env back to rev-1 so rev-1 is active & compatible -> rollback preserves doc B by re-embedding into d6b_col!
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-1")
    reset_settings()
    assert migration_cli(["rollback", "--persist-dir", str(chroma_dir), "--collection", "d6b_col", "--json"]) == 0

    restarted_ok = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", auto_migrate=True)
    assert restarted_ok.collection_name == "d6b_col"
    assert sorted(d.document_id for d in restarted_ok.list_documents()) == ["doc_a", "doc_b"]
    assert restarted_ok.count_chunks() == 2

    # Subsequent indexing after rollback succeeds cleanly
    restarted_ok.add_chunks(
        [Document(page_content="Post-rollback document C.", metadata={"chunk_id": "c0", "chunk_index": 0})],
        _make_info("doc_c", "c.txt"),
    )
    assert restarted_ok.count_chunks() == 3

    # Verify rollback pinning prevents automatic remigration if restarted with rev-2!
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-2")
    reset_settings()
    with pytest.raises(EmbeddingIdentityMismatchError, match="Automatic remigration is suppressed"):
        VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", auto_migrate=True)

    # Status CLI reports mismatch cleanly; explicit migrate unpins and migrates
    assert migration_cli(["status", "--persist-dir", str(chroma_dir), "--collection", "d6b_col"]) == 2
    assert migration_cli(["migrate", "--persist-dir", str(chroma_dir), "--collection", "d6b_col", "--json"]) == 0
    post_explicit = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", auto_migrate=True)
    assert post_explicit.inspect_collection_embedding_state()["rollback_pinned"] is False
    assert post_explicit.count_chunks() == 3

    # Also verify explicit --discard-newer flag when unsafe rollback is intentionally forced + deletion propagation & crash recovery
    post_explicit.add_chunks(
        [Document(page_content="Ephemeral doc D.", metadata={"chunk_id": "d0", "chunk_index": 0})],
        _make_info("doc_d", "d.txt"),
    )
    assert migration_cli(["rollback", "--persist-dir", str(chroma_dir), "--collection", "d6b_col", "--discard-newer", "--json"]) == 0
    after_discard = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", check_compatibility=False)
    assert sorted(d.document_id for d in after_discard.list_documents()) == ["doc_a", "doc_b", "doc_c"]

    # Simulated interrupted rollback (`status == rollback_in_progress`) leaves pointer & registry synchronized on restart
    s_json = json.loads((chroma_dir / "d6b_col__state.json").read_text(encoding="utf-8"))
    s_json["migration"] = {
        "status": "rollback_in_progress",
        "source_collection": "d6b_col",
        "target_collection": s_json.get("previous_collection"),
        "started_at": "2026-12-14T00:00:00Z",
        "completed_at": None,
        "error": None,
    }
    (chroma_dir / "d6b_col__state.json").write_text(json.dumps(s_json), encoding="utf-8")
    recovered_rb = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", check_compatibility=False)
    assert recovered_rb.inspect_collection_embedding_state()["migration_state"]["status"] == "recovered_aborted_rollback"
    assert sorted(d.document_id for d in recovered_rb.list_documents()) == ["doc_a", "doc_b", "doc_c"]

    # Post-migration delete propagates consistently across rollback instead of resurrecting deleted docs
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "rev-2")
    reset_settings()
    assert migration_cli(["migrate", "--persist-dir", str(chroma_dir), "--collection", "d6b_col", "--json"]) == 0
    post_mig2 = VectorStoreManager(persist_dir=chroma_dir, collection_name="d6b_col", auto_migrate=False)
    ok_del, _ = post_mig2.delete_document("doc_c")
    assert ok_del
    rb_del = post_mig2.rollback_migration()
    assert rb_del["propagated_deleted_docs"] == 1
    assert sorted(d.document_id for d in post_mig2.list_documents()) == ["doc_a", "doc_b"]
