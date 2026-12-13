"""Persistent ChromaDB vector store manager with safe replacement, full embedding identity, and versioned migration."""

import json
import os
import shutil
import threading
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Callable
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import DocumentInfo
from app.services.embeddings import (
    get_embeddings_model,
    get_active_embedding_identity,
    EmbeddingProviderError,
)
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.vector_store")

# Registry of callbacks invoked when a collection mutates (persist_dir_str, collection_name)
_mutation_hooks: List[Callable[[str, str], None]] = []

IDENTITY_KEYS = (
    "embedding_provider",
    "embedding_model",
    "embedding_model_revision",
    "embedding_implementation_type",
    "embedding_execution_mode",
    "embedding_dim",
    "embedding_normalize",
    "preprocessing_version",
    "embedding_schema_version",
)


def register_store_mutation_hook(hook: Callable[[str, str], None]) -> None:
    """Register a callback notified whenever chunks/documents in a store change."""
    if hook not in _mutation_hooks:
        _mutation_hooks.append(hook)


def _notify_store_mutated(persist_dir: Path, collection_name: str) -> None:
    resolved = str(persist_dir.resolve())
    for hook in _mutation_hooks:
        try:
            hook(resolved, collection_name)
        except Exception as exc:
            logger.warning(f"Store mutation hook failed: {exc}")


class EmbeddingDimensionMismatchError(RuntimeError):
    """Raised when stored collection vectors/identity mismatch active embeddings."""


class EmbeddingIdentityMismatchError(EmbeddingDimensionMismatchError):
    """Raised when collection embedding provider, model, revision, mode, or normalization mismatches."""


class VectorStoreManager:
    """Manages persistent vector storage in ChromaDB with staged replacement and recoverable versioned migration.

    Note on persistence guarantees: ChromaDB (SQLite + HNSW segment files) does not provide multi-collection
    distributed ACID transactions. Replacement safety uses embed-before-mutate staging + lock serialization, and
    migration uses versioned collections + atomic OS pointer replacement (`os.replace`) while retaining the
    previous collection for rollback.
    """

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        auto_migrate: bool = True,
        reset_on_init: bool = False,
    ):
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir is not None else Path(settings.CHROMA_PERSIST_DIR)
        self.base_collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.registry_file = self.persist_dir / "documents_registry.json"
        self.state_file = self.persist_dir / f"{self.base_collection_name}__state.json"
        self._lock = threading.RLock()

        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
        )

        self._load_state()
        if reset_on_init:
            self.collection_name = self.base_collection_name
            identity_meta = {"hnsw:space": "cosine", **get_active_embedding_identity()}
            for col in list(self.client.list_collections()):
                if col.name == self.base_collection_name or col.name.startswith(f"{self.base_collection_name}__"):
                    try:
                        self.client.delete_collection(name=col.name)
                    except Exception:
                        pass
            self._state = self._default_state()
            self._save_state()
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=identity_meta,
            )
            self._registry = {}
            self._save_registry()
        else:
            self._recover_interrupted_migration_if_needed()

            self.collection_name = self._state.get("active_collection") or self.base_collection_name
            identity_meta = {"hnsw:space": "cosine", **get_active_embedding_identity()}
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=identity_meta,
            )
            self._load_registry()
            self._ensure_collection_compatibility(auto_migrate=auto_migrate)

    # ------------------------------------------------------------------
    # Atomic JSON State & Document Registry Persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
        tmp_path = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:8]}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

    def _default_state(self) -> Dict[str, Any]:
        return {
            "base_collection": self.base_collection_name,
            "active_collection": self.base_collection_name,
            "previous_collection": None,
            "migration": {
                "status": "idle",
                "source_collection": None,
                "target_collection": None,
                "started_at": None,
                "completed_at": None,
                "error": None,
            },
        }

    def _load_state(self) -> None:
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict) and loaded.get("active_collection"):
                    self._state = loaded
                    return
            except Exception as e:
                logger.warning(f"Failed to load collection state pointer: {e}; initializing default state.")
        self._state = self._default_state()
        self._write_json_atomic(self.state_file, self._state)

    def _save_state(self) -> None:
        self._write_json_atomic(self.state_file, self._state)

    def _recover_interrupted_migration_if_needed(self) -> None:
        """Recover safely if a prior process crashed mid-migration, preserving active collection."""
        mig = self._state.get("migration") or {}
        if mig.get("status") != "in_progress":
            return

        aborted_target = mig.get("target_collection")
        active_col = self._state.get("active_collection") or self.base_collection_name
        logger.warning(
            f"Detected interrupted migration toward '{aborted_target}'. "
            f"Retaining intact active collection '{active_col}'."
        )
        if aborted_target and aborted_target != active_col:
            try:
                self.client.delete_collection(name=aborted_target)
            except Exception:
                pass

        self._state["migration"] = {
            "status": "recovered_aborted",
            "source_collection": mig.get("source_collection"),
            "target_collection": None,
            "started_at": mig.get("started_at"),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": "Recovered from interrupted migration; active collection preserved.",
        }
        self._save_state()

    def _load_registry(self) -> None:
        """Load document metadata registry from disk."""
        if self.registry_file.exists():
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    self._registry: Dict[str, Dict[str, Any]] = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load document registry: {e}. Resetting registry.")
                self._registry = {}
        else:
            self._registry = {}

    def _save_registry(self) -> None:
        """Persist document registry atomically to disk."""
        try:
            self._write_json_atomic(self.registry_file, self._registry)
        except Exception as e:
            logger.error(f"Failed to save document registry: {e}")

    # ------------------------------------------------------------------
    # Embedding Identity Validation & Migration
    # ------------------------------------------------------------------

    @staticmethod
    def _diff_embedding_identity(
        stored_meta: Dict[str, Any],
        actual_dim: Optional[int],
        expected_identity: Dict[str, Any],
    ) -> List[str]:
        reasons: List[str] = []
        expected_dim = int(expected_identity["embedding_dim"])
        if actual_dim is not None and actual_dim != expected_dim:
            reasons.append(f"vector_dim stored={actual_dim} vs active={expected_dim}")

        for key in IDENTITY_KEYS:
            expected_val = expected_identity.get(key)
            if key not in stored_meta:
                reasons.append(f"missing metadata '{key}' (active={expected_val})")
                continue
            stored_val = stored_meta.get(key)
            if isinstance(expected_val, bool):
                if bool(stored_val) != expected_val:
                    reasons.append(f"{key} stored={stored_val} vs active={expected_val}")
            elif isinstance(expected_val, int):
                try:
                    if int(stored_val) != expected_val:
                        reasons.append(f"{key} stored={stored_val} vs active={expected_val}")
                except (TypeError, ValueError):
                    reasons.append(f"{key} stored={stored_val} vs active={expected_val}")
            else:
                if str(stored_val) != str(expected_val):
                    reasons.append(f"{key} stored={stored_val} vs active={expected_val}")
        return reasons

    def inspect_collection_embedding_state(self) -> Dict[str, Any]:
        """Inspect active Chroma collection vector dimension and stored identity metadata."""
        count = self.collection.count()
        meta = dict(self.collection.metadata or {})
        actual_dim: Optional[int] = None
        if count > 0:
            sample = self.collection.peek(1)
            embs = sample.get("embeddings")
            if embs is not None and len(embs) > 0:
                actual_dim = len(embs[0])
        return {
            "base_collection": self.base_collection_name,
            "collection_name": self.collection_name,
            "previous_collection": self._state.get("previous_collection"),
            "migration_state": self._state.get("migration"),
            "count": count,
            "actual_dim": actual_dim,
            "metadata": meta,
            "active_identity": get_active_embedding_identity(),
        }

    def _backup_persist_dir(self, tag: str) -> Path:
        """Create a filesystem backup of the current persist directory prior to migration."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_dir = self.persist_dir.parent / f"{self.persist_dir.name}_backup_{tag}_{ts}"
        shutil.copytree(self.persist_dir, backup_dir, dirs_exist_ok=True)
        logger.info(f"Created ChromaDB backup at '{backup_dir}'.")
        return backup_dir

    def _ensure_collection_compatibility(self, auto_migrate: bool = True) -> None:
        """Verify stored vectors match full active embedding identity, migrating recoverably if mismatched."""
        expected_identity = get_active_embedding_identity()
        state = self.inspect_collection_embedding_state()
        count = state["count"]
        actual_dim = state["actual_dim"]
        meta = state["metadata"]

        reasons = self._diff_embedding_identity(meta, actual_dim if count > 0 else None, expected_identity)
        if not reasons:
            return

        # Empty collections can safely adopt updated metadata schema cleanly without migration
        if count == 0:
            try:
                self.collection.modify(metadata={"hnsw:space": "cosine", **expected_identity})
            except Exception:
                self.client.delete_collection(name=self.collection_name)
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine", **expected_identity},
                )
            return

        reason_str = "; ".join(reasons)
        if not auto_migrate:
            raise EmbeddingIdentityMismatchError(
                f"Collection '{self.collection_name}' ({count} vectors) is incompatible with active embedding "
                f"identity [{reason_str}]. Controlled migration is required."
            )

        logger.warning(
            f"Detected embedding identity mismatch in '{self.collection_name}' [{reason_str}]. "
            "Starting versioned backup and recoverable migration..."
        )
        tag = f"{actual_dim or expected_identity['embedding_dim']}d"
        self.migrate_collection_embeddings(backup_tag=tag)

    def _verify_collection_integrity(
        self,
        target_col,
        expected_ids: List[str],
        expected_metas: List[Dict[str, Any]],
        sample_query_embedding: Optional[List[float]],
    ) -> None:
        """Verify chunk counts, document ID preservation, metadata preservation, and query readiness."""
        actual_count = target_col.count()
        if actual_count != len(expected_ids):
            raise RuntimeError(
                f"Migration count verification failed: expected {len(expected_ids)} chunks, got {actual_count}."
            )
        if not expected_ids:
            return

        fetched = target_col.get(include=["metadatas"])
        fetched_ids = set(fetched.get("ids") or [])
        if fetched_ids != set(expected_ids):
            raise RuntimeError("Migration verification failed: chunk ID set mismatch in replacement collection.")

        expected_doc_ids = {str((m or {}).get("document_id", "")) for m in expected_metas}
        fetched_doc_ids = {str((m or {}).get("document_id", "")) for m in (fetched.get("metadatas") or [])}
        if expected_doc_ids != fetched_doc_ids:
            raise RuntimeError("Migration verification failed: document metadata IDs were not preserved.")

        if sample_query_embedding is not None:
            probe = target_col.query(query_embeddings=[sample_query_embedding], n_results=1)
            if not probe or not probe.get("ids") or not probe["ids"][0]:
                raise RuntimeError("Migration verification failed: replacement collection failed retrieval readiness probe.")

    def migrate_collection_embeddings(self, backup_tag: str = "legacy") -> Dict[str, Any]:
        """Build a new versioned collection, verify integrity, atomically switch pointer, and keep rollback copy."""
        with self._lock:
            expected_identity = get_active_embedding_identity()
            expected_dim = int(expected_identity["embedding_dim"])
            source_name = self.collection_name
            backup_path = self._backup_persist_dir(backup_tag)

            existing = self.collection.get(include=["documents", "metadatas"])
            all_ids = existing.get("ids") or []
            all_docs = existing.get("documents") or []
            all_metas = existing.get("metadatas") or []

            # Exclude any lingering non-active staging chunks from migration
            ids: List[str] = []
            docs: List[str] = []
            metas: List[Dict[str, Any]] = []
            for cid, doc_text, meta in zip(all_ids, all_docs, all_metas):
                clean_meta = dict(meta or {})
                if clean_meta.get("chunk_status") == "staging":
                    continue
                clean_meta["chunk_status"] = "active"
                ids.append(cid)
                docs.append(doc_text)
                metas.append(clean_meta)

            schema_ver = expected_identity["embedding_schema_version"]
            target_name = f"{self.base_collection_name}__v{schema_ver}_{uuid.uuid4().hex[:8]}"

            self._state["migration"] = {
                "status": "in_progress",
                "source_collection": source_name,
                "target_collection": target_name,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "error": None,
            }
            self._save_state()

            target_col = None
            try:
                embed_model = get_embeddings_model()
                new_embeddings = embed_model.embed_documents(docs) if docs else []
                if new_embeddings:
                    actual = len(new_embeddings[0])
                    if actual != expected_dim or any(len(vec) != expected_dim for vec in new_embeddings):
                        raise EmbeddingDimensionMismatchError(
                            f"Active embedding dimension ({actual}) does not match configured EMBEDDING_DIM ({expected_dim})."
                        )

                target_col = self.client.create_collection(
                    name=target_name,
                    metadata={"hnsw:space": "cosine", **expected_identity},
                )
                if ids:
                    batch_size = 200
                    for i in range(0, len(ids), batch_size):
                        target_col.add(
                            ids=ids[i : i + batch_size],
                            embeddings=new_embeddings[i : i + batch_size],
                            documents=docs[i : i + batch_size],
                            metadatas=metas[i : i + batch_size],
                        )

                sample_q = new_embeddings[0] if new_embeddings else None
                self._verify_collection_integrity(target_col, ids, metas, sample_q)

                # Switch active pointer ONLY after target collection passed all checks.
                # Retain source_name as previous_collection for rollback!
                self._state["previous_collection"] = source_name
                self._state["active_collection"] = target_name
                self._state["migration"] = {
                    "status": "completed",
                    "source_collection": source_name,
                    "target_collection": target_name,
                    "started_at": self._state["migration"]["started_at"],
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error": None,
                }
                self._save_state()

                self.collection_name = target_name
                self.collection = target_col
                self._save_registry()
                _notify_store_mutated(self.persist_dir, self.collection_name)

                logger.info(
                    f"Migrated '{source_name}' -> '{target_name}' ({len(ids)} chunks, dim={expected_dim}, "
                    f"provider={expected_identity['embedding_provider']}/{expected_identity['embedding_execution_mode']}). "
                    f"Previous collection retained for rollback; backup at '{backup_path}'."
                )
                return {
                    "migrated_chunks": len(ids),
                    "new_dim": expected_dim,
                    "backup_path": str(backup_path),
                    "embedding_model": expected_identity["embedding_model"],
                    "source_collection": source_name,
                    "active_collection": target_name,
                    "previous_collection": source_name,
                }
            except Exception as exc:
                if target_col is not None:
                    try:
                        self.client.delete_collection(name=target_name)
                    except Exception:
                        pass
                self._state["migration"] = {
                    "status": "failed",
                    "source_collection": source_name,
                    "target_collection": target_name,
                    "started_at": self._state["migration"]["started_at"],
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error": str(exc),
                }
                self._save_state()
                logger.error(f"Migration from '{source_name}' aborted; original collection intact: {exc}")
                raise

    def rollback_migration(self) -> Dict[str, Any]:
        """Switch the active collection pointer back to the retained previous collection."""
        with self._lock:
            prev_name = self._state.get("previous_collection")
            curr_name = self.collection_name
            if not prev_name:
                raise RuntimeError("No previous collection is recorded for rollback.")

            try:
                prev_col = self.client.get_collection(name=prev_name)
            except Exception as exc:
                raise RuntimeError(f"Previous collection '{prev_name}' is unavailable for rollback: {exc}") from exc

            self._state["active_collection"] = prev_name
            self._state["previous_collection"] = curr_name
            self._state["migration"] = {
                "status": "rolled_back",
                "source_collection": curr_name,
                "target_collection": prev_name,
                "started_at": self._state.get("migration", {}).get("started_at"),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error": None,
            }
            self._save_state()

            self.collection_name = prev_name
            self.collection = prev_col
            _notify_store_mutated(self.persist_dir, self.collection_name)

            logger.info(f"Rolled back active collection pointer '{curr_name}' -> '{prev_name}'.")
            return {
                "active_collection": prev_name,
                "previous_collection": curr_name,
                "count": prev_col.count(),
            }

    def _validate_runtime_embedding_compatibility(self, query_vec: Optional[List[float]] = None) -> None:
        """Ensure active runtime embeddings match the active collection identity before querying."""
        expected_identity = get_active_embedding_identity()
        state = self.inspect_collection_embedding_state()
        if state["count"] > 0:
            reasons = self._diff_embedding_identity(
                state["metadata"],
                state["actual_dim"],
                expected_identity,
            )
            if reasons:
                raise EmbeddingIdentityMismatchError(
                    f"Refusing query against '{self.collection_name}' due to incompatible embedding identity: "
                    + "; ".join(reasons)
                )
        if query_vec is not None and len(query_vec) != int(expected_identity["embedding_dim"]):
            raise EmbeddingDimensionMismatchError(
                f"Query embedding dimension ({len(query_vec)}) mismatches expected ({expected_identity['embedding_dim']})."
            )

    # ------------------------------------------------------------------
    # Staged Document Replacement & Deletion (M1)
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        documents: List[Document],
        doc_info: DocumentInfo,
        batch_size: int = 200,
    ) -> int:
        """Embed first, stage new versioned chunks, verify, promote, and only then retire old chunks."""
        if not documents:
            return 0

        with trace_span(
            "vector_store.add_chunks",
            {"document_id": doc_info.document_id, "chunks_count": len(documents)},
        ):
            with self._lock:
                # 0. Fail early if active collection embedding identity is incompatible
                self._validate_runtime_embedding_compatibility()

                expected_identity = get_active_embedding_identity()
                expected_dim = int(expected_identity["embedding_dim"])

                # 1. Compute & validate all replacement embeddings BEFORE mutating existing state
                embed_model = get_embeddings_model()
                texts = [doc.page_content for doc in documents]
                embeddings = embed_model.embed_documents(texts)
                if len(embeddings) != len(texts):
                    raise EmbeddingProviderError(
                        f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}.",
                        status_code=502,
                    )
                for idx, vec in enumerate(embeddings):
                    if len(vec) != expected_dim:
                        raise EmbeddingDimensionMismatchError(
                            f"Chunk {idx} embedding dim ({len(vec)}) mismatches active collection dim ({expected_dim})."
                        )

                # 2. Identify existing chunks to replace (same doc_id or same filename)
                existing_ids_to_retire: List[str] = []
                for d_id, meta in list(self._registry.items()):
                    if d_id == doc_info.document_id or meta.get("filename") == doc_info.filename:
                        existing_ids_to_retire.append(d_id)

                old_chroma_ids: List[str] = []
                for old_did in existing_ids_to_retire:
                    try:
                        found = self.collection.get(where={"document_id": old_did}, include=[])
                        old_chroma_ids.extend(found.get("ids") or [])
                    except Exception:
                        pass

                # 3. Stage replacement chunks with a unique version tag so partial writes never collide or leak
                doc_version = uuid.uuid4().hex[:12]
                staged_chroma_ids = [
                    f"{doc_info.document_id}__v_{doc_version}__chunk_{i}"
                    for i in range(len(documents))
                ]
                staging_metadatas = [
                    {
                        "chunk_id": doc.metadata.get("chunk_id", f"{doc_info.document_id}_chunk_{i}"),
                        "document_id": doc_info.document_id,
                        "filename": doc_info.filename,
                        "chunk_index": int(doc.metadata.get("chunk_index", i)),
                        "total_chunks": int(len(documents)),
                        "start_char": int(doc.metadata.get("start_char", 0)),
                        "end_char": int(doc.metadata.get("end_char", len(doc.page_content))),
                        "doc_version": doc_version,
                        "chunk_status": "staging",
                    }
                    for i, doc in enumerate(documents)
                ]
                active_metadatas = [
                    {**m, "chunk_status": "active"} for m in staging_metadatas
                ]

                inserted_ids: List[str] = []
                try:
                    for i in range(0, len(staged_chroma_ids), batch_size):
                        batch_ids = staged_chroma_ids[i : i + batch_size]
                        self.collection.upsert(
                            ids=batch_ids,
                            embeddings=embeddings[i : i + batch_size],
                            documents=texts[i : i + batch_size],
                            metadatas=staging_metadatas[i : i + batch_size],
                        )
                        inserted_ids.extend(batch_ids)

                    verify = self.collection.get(ids=staged_chroma_ids, include=[])
                    if len(verify.get("ids") or []) != len(staged_chroma_ids):
                        raise RuntimeError("Staged replacement verification failed: incomplete chunk write.")

                    # Promote staged chunks to active BEFORE deleting old chunks
                    for i in range(0, len(staged_chroma_ids), batch_size):
                        self.collection.update(
                            ids=staged_chroma_ids[i : i + batch_size],
                            metadatas=active_metadatas[i : i + batch_size],
                        )
                except Exception as stage_exc:
                    if inserted_ids:
                        try:
                            self.collection.delete(ids=inserted_ids)
                        except Exception as cleanup_exc:
                            logger.error(f"Failed cleaning staged chunks after error: {cleanup_exc}")
                    logger.error(
                        f"Staged replacement aborted for '{doc_info.filename}'; original document preserved: {stage_exc}"
                    )
                    raise

                # 4. Retire old version chunks and update document registry + notify BM25
                if old_chroma_ids:
                    retire_set = [cid for cid in old_chroma_ids if cid not in set(staged_chroma_ids)]
                    if retire_set:
                        self.collection.delete(ids=retire_set)

                for old_did in existing_ids_to_retire:
                    if old_did != doc_info.document_id and old_did in self._registry:
                        del self._registry[old_did]

                doc_record = doc_info.model_dump()
                doc_record["doc_version"] = doc_version
                self._registry[doc_info.document_id] = doc_record
                self._save_registry()
                _notify_store_mutated(self.persist_dir, self.collection_name)

                logger.info(
                    f"Successfully indexed {len(documents)} chunks for document {doc_info.filename} "
                    f"({doc_info.document_id}, version={doc_version})"
                )
                return len(documents)

    def add_passages_batch(
        self,
        ids: List[str],
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        embeddings: Optional[List[List[float]]] = None,
        batch_size: int = 200,
    ) -> int:
        """Index pre-chunked passages (used by unified benchmark ingestion)."""
        if not ids:
            return 0
        with self._lock:
            self._validate_runtime_embedding_compatibility()
            if embeddings is None:
                embed_model = get_embeddings_model()
                embeddings = embed_model.embed_documents(texts)

            normalized_metas = [
                {**dict(m or {}), "chunk_status": "active"} for m in metadatas
            ]
            for i in range(0, len(ids), batch_size):
                self.collection.upsert(
                    ids=ids[i : i + batch_size],
                    embeddings=embeddings[i : i + batch_size],
                    documents=texts[i : i + batch_size],
                    metadatas=normalized_metas[i : i + batch_size],
                )
            _notify_store_mutated(self.persist_dir, self.collection_name)
            return self.collection.count()

    def reset_collection(self) -> None:
        """Clear and recreate the current active collection cleanly."""
        with self._lock:
            identity_meta = {"hnsw:space": "cosine", **get_active_embedding_identity()}
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=identity_meta,
            )
            self._registry = {}
            self._save_registry()
            _notify_store_mutated(self.persist_dir, self.collection_name)

    def delete_document(self, document_id: str) -> Tuple[bool, int]:
        """Delete a document and all its associated vector chunks from ChromaDB."""
        with trace_span("vector_store.delete_document", {"document_id": document_id}):
            with self._lock:
                initial_count = self.collection.count()

                try:
                    self.collection.delete(where={"document_id": document_id})
                except Exception as e:
                    logger.warning(f"Chroma delete with where-filter encountered: {e}")

                new_count = self.collection.count()
                deleted_count = max(0, initial_count - new_count)

                if document_id in self._registry:
                    del self._registry[document_id]
                    self._save_registry()

                _notify_store_mutated(self.persist_dir, self.collection_name)
                return True, deleted_count

    def list_documents(self) -> List[DocumentInfo]:
        """Return list of all indexed documents."""
        with self._lock:
            docs = []
            for d_id, data in self._registry.items():
                try:
                    docs.append(DocumentInfo(**data))
                except Exception as e:
                    logger.warning(f"Invalid registry entry {d_id}: {e}")
            return docs

    def count_chunks(self) -> int:
        """Return total number of active vector chunks stored."""
        return self.collection.count()

    def similarity_search_with_score(
        self,
        query: str,
        top_k: int = 4,
    ) -> List[Tuple[Document, float]]:
        """Retrieve most similar active chunks with cosine similarity score in [0.0, 1.0]."""
        with self._lock:
            total_chunks = self.collection.count()
            if total_chunks == 0:
                return []

            self._validate_runtime_embedding_compatibility()
            actual_k = min(top_k, total_chunks)

            with trace_span("vector_store.similarity_search", {"query": query, "top_k": actual_k}):
                embed_model = get_embeddings_model()
                query_embedding = embed_model.embed_query(query)
                self._validate_runtime_embedding_compatibility(query_vec=query_embedding)

                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=actual_k,
                    include=["documents", "metadatas", "distances"],
                )

                retrieved: List[Tuple[Document, float]] = []
                if not results or not results.get("documents") or not results["documents"][0]:
                    return retrieved

                docs = results["documents"][0]
                metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
                distances = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

                for doc_text, meta, dist in zip(docs, metas, distances):
                    clean_meta = meta or {}
                    if clean_meta.get("chunk_status") == "staging":
                        continue
                    similarity = max(0.0, min(1.0, 1.0 - dist))
                    doc = Document(page_content=doc_text, metadata=clean_meta)
                    retrieved.append((doc, round(similarity, 4)))

                return retrieved


_vector_store_instance: Optional[VectorStoreManager] = None


def get_vector_store_manager() -> VectorStoreManager:
    """Singleton getter for VectorStoreManager."""
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStoreManager()
    return _vector_store_instance


def reset_vector_store_manager() -> None:
    """Reset singleton (for testing)."""
    global _vector_store_instance
    _vector_store_instance = None
