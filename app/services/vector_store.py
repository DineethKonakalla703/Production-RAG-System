"""Persistent ChromaDB vector store manager with recoverable replacement, full embedding identity, and safe rollback."""

import copy
import json
import os
import shutil
import threading
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Callable, Set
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


class UnsafeRollbackError(RuntimeError):
    """Raised when rolling back a migration would silently drop or corrupt newer indexed documents."""


class VectorStoreManager:
    """Manages persistent vector storage in ChromaDB with recoverable replacement and safe versioned rollback.

    Note on persistence guarantees: ChromaDB (SQLite + HNSW segment files) does not provide multi-collection
    distributed ACID transactions, and `threading.RLock()` only serializes threads within a single process
    (`--workers 1`). Crash recovery uses durable OS-atomic write-ahead state/journal files (`os.replace` +
    `fsync`) alongside version-filtered retrieval so at most one logical document version is ever visible.
    """

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        auto_migrate: bool = True,
        reset_on_init: bool = False,
        check_compatibility: bool = True,
    ):
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir is not None else Path(settings.CHROMA_PERSIST_DIR)
        self.base_collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.registry_file = self.persist_dir / "documents_registry.json"
        self.state_file = self.persist_dir / f"{self.base_collection_name}__state.json"
        self.op_journal_file = self.persist_dir / f"{self.base_collection_name}__op_journal.json"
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
            self._clear_op_journal()
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=identity_meta,
            )
            self._registry = {}
            self._save_registry(strict=False)
            self._record_collection_registry_snapshot(self.collection_name)
        else:
            self._recover_interrupted_migration_if_needed()

            self.collection_name = self._state.get("active_collection") or self.base_collection_name
            identity_meta = {"hnsw:space": "cosine", **get_active_embedding_identity()}
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=identity_meta,
            )
            self._load_registry()
            self._recover_interrupted_replacement_if_needed()
            if check_compatibility:
                self._ensure_collection_compatibility(auto_migrate=auto_migrate)

    # ------------------------------------------------------------------
    # Atomic JSON State, Journal & Document Registry Persistence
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
            "rollback_pinned": False,
            "collection_registries": {},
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
                    loaded.setdefault("rollback_pinned", False)
                    loaded.setdefault("collection_registries", {})
                    self._state = loaded
                    return
            except Exception as e:
                logger.warning(f"Failed to load collection state pointer: {e}; initializing default state.")
        self._state = self._default_state()
        self._write_json_atomic(self.state_file, self._state)

    def _save_state(self) -> None:
        self._write_json_atomic(self.state_file, self._state)

    def _record_collection_registry_snapshot(self, col_name: str) -> None:
        regs = self._state.setdefault("collection_registries", {})
        regs[col_name] = copy.deepcopy(self._registry)
        self._save_state()

    def _load_op_journal(self) -> Optional[Dict[str, Any]]:
        if not self.op_journal_file.exists():
            return None
        try:
            with open(self.op_journal_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning(f"Failed reading replacement op journal: {exc}")
            return None

    def _save_op_journal(self, journal: Dict[str, Any]) -> None:
        self._write_json_atomic(self.op_journal_file, journal)

    def _clear_op_journal(self) -> None:
        try:
            self.op_journal_file.unlink(missing_ok=True)
        except Exception:
            pass

    def _recover_interrupted_migration_if_needed(self) -> None:
        """Recover safely if a prior process crashed mid-migration or mid-rollback, keeping active state consistent."""
        mig = self._state.get("migration") or {}
        mig_status = mig.get("status")
        if mig_status == "rollback_in_progress":
            active_col = self._state.get("active_collection") or self.base_collection_name
            registries = self._state.get("collection_registries") or {}
            logger.warning(
                f"Detected interrupted rollback toward '{mig.get('target_collection')}'. "
                f"Restoring registry snapshot to match intact active collection '{active_col}'."
            )
            if active_col in registries:
                self._registry = copy.deepcopy(registries[active_col])
                self._save_registry(strict=False)
            self._state["migration"] = {
                "status": "recovered_aborted_rollback",
                "source_collection": mig.get("source_collection"),
                "target_collection": None,
                "started_at": mig.get("started_at"),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error": "Recovered from interrupted rollback; active collection and registry synchronized.",
            }
            self._save_state()
            return

        if mig_status != "in_progress":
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

    def _recover_interrupted_replacement_if_needed(self) -> None:
        """Idempotently reconcile any interrupted add_chunks/replacement operation using the durable op journal."""
        journal = self._load_op_journal()
        if not journal or journal.get("status") in (None, "idle", "completed"):
            return

        status = journal.get("status")
        staged_ids: List[str] = list(journal.get("staged_chroma_ids") or [])
        old_ids: List[str] = list(journal.get("old_chroma_ids") or [])
        old_records: Dict[str, Dict[str, Any]] = dict(journal.get("old_records") or {})
        new_doc_id = journal.get("new_doc_id")
        new_record = journal.get("new_record")
        recovery_complete = True

        logger.warning(
            f"Recovering interrupted replacement operation (status={status}, doc={new_doc_id})."
        )
        if status in ("staging", "rollback_cleanup_pending"):
            # Staging never completed or rollback cleanup pending: discard staged chunks, preserve old version
            if staged_ids:
                try:
                    self.collection.delete(ids=staged_ids)
                except Exception as exc:
                    recovery_complete = False
                    logger.warning(f"Failed deleting uncommitted staged chunks during recovery: {exc}")
            if new_doc_id and new_doc_id not in old_records and new_doc_id in self._registry:
                del self._registry[new_doc_id]
            for old_did, rec in old_records.items():
                self._registry[old_did] = rec
            self._save_registry(strict=False)
            self._record_collection_registry_snapshot(self.collection_name)
        elif status == "promoted_committing":
            # Crash happened during promote/retire/registry-commit window:
            # Complete forward if old chunks were already retired; otherwise roll back to intact old version.
            old_present = 0
            if old_ids:
                try:
                    old_present = len((self.collection.get(ids=old_ids, include=[]) or {}).get("ids") or [])
                except Exception:
                    old_present = 0
            if old_ids and old_present == len(old_ids):
                if staged_ids:
                    try:
                        self.collection.delete(ids=staged_ids)
                    except Exception as exc:
                        recovery_complete = False
                        logger.warning(f"Failed deleting staged chunks during rollback recovery: {exc}")
                if new_doc_id and new_doc_id not in old_records and new_doc_id in self._registry:
                    del self._registry[new_doc_id]
                for old_did, rec in old_records.items():
                    self._registry[old_did] = rec
            else:
                if old_ids:
                    retire_set = [cid for cid in old_ids if cid not in set(staged_ids)]
                    if retire_set:
                        try:
                            self.collection.delete(ids=retire_set)
                        except Exception:
                            recovery_complete = False
                if new_doc_id and isinstance(new_record, dict):
                    self._registry[new_doc_id] = new_record
                for old_did in old_records:
                    if old_did != new_doc_id and old_did in self._registry:
                        del self._registry[old_did]
            self._save_registry(strict=False)
            self._record_collection_registry_snapshot(self.collection_name)
        elif status == "committed_retire_pending":
            # New version already committed to registry; finish retiring old chunks
            retire_set = [cid for cid in old_ids if cid not in set(staged_ids)]
            if retire_set:
                try:
                    self.collection.delete(ids=retire_set)
                except Exception as exc:
                    recovery_complete = False
                    logger.warning(f"Failed retiring old chunks during recovery: {exc}")
            if new_doc_id and isinstance(new_record, dict):
                self._registry[new_doc_id] = new_record
            for old_did in old_records:
                if old_did != new_doc_id and old_did in self._registry:
                    del self._registry[old_did]
            self._save_registry(strict=False)
            self._record_collection_registry_snapshot(self.collection_name)

        if recovery_complete:
            self._clear_op_journal()
        _notify_store_mutated(self.persist_dir, self.collection_name)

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

    def _save_registry(self, strict: bool = True) -> None:
        """Persist document registry atomically to disk."""
        try:
            self._write_json_atomic(self.registry_file, self._registry)
        except Exception as e:
            logger.error(f"Failed to save document registry: {e}")
            if strict:
                raise

    # ------------------------------------------------------------------
    # Active-Version Visibility Guard (Chroma + BM25)
    # ------------------------------------------------------------------

    def is_chunk_active_version(self, meta: Optional[Dict[str, Any]]) -> bool:
        """Verify chunk is promoted active and matches the logical document's canonical active version."""
        clean_meta = meta or {}
        chunk_status = clean_meta.get("chunk_status")
        if chunk_status is not None and chunk_status != "active":
            return False

        # Benchmark collections indexed via add_passages_batch() have empty _registry
        if not self._registry:
            return True

        chunk_ver = clean_meta.get("doc_version")
        doc_id = clean_meta.get("document_id")
        filename = clean_meta.get("filename")

        if doc_id and doc_id in self._registry:
            active_ver = self._registry[doc_id].get("doc_version")
            if active_ver and chunk_ver and chunk_ver != active_ver:
                return False
            return True

        # Exclude leftover unretired chunks belonging to a superseded doc_id for the same filename
        if filename and chunk_ver is not None:
            for reg_did, rec in self._registry.items():
                if rec.get("filename") == filename and reg_did != doc_id:
                    return False
        return True

    # ------------------------------------------------------------------
    # Embedding Identity Validation, Migration & Safe Rollback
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

    @staticmethod
    def _peek_collection_dim(col, meta: Dict[str, Any]) -> Optional[int]:
        try:
            sample = col.peek(1)
            embs = sample.get("embeddings")
            if embs is not None and len(embs) > 0:
                return len(embs[0])
        except Exception as exc:
            logger.debug(f"peek(1) fell back to stored metadata dim: {exc}")
        raw_dim = meta.get("embedding_dim")
        if raw_dim is not None:
            try:
                return int(raw_dim)
            except (TypeError, ValueError):
                return None
        return None

    def inspect_collection_embedding_state(self) -> Dict[str, Any]:
        """Inspect active Chroma collection vector dimension, state pointer, and identity metadata."""
        count = self.collection.count()
        meta = dict(self.collection.metadata or {})
        actual_dim: Optional[int] = None
        if count > 0:
            actual_dim = self._peek_collection_dim(self.collection, meta)

        prev_name = self._state.get("previous_collection")
        post_mig_drift: List[str] = []
        if prev_name:
            prev_reg = (self._state.get("collection_registries") or {}).get(prev_name)
            if isinstance(prev_reg, dict):
                post_mig_drift = sorted(self._detect_registry_drift(self._registry, prev_reg))

        return {
            "base_collection": self.base_collection_name,
            "collection_name": self.collection_name,
            "previous_collection": prev_name,
            "rollback_pinned": bool(self._state.get("rollback_pinned", False)),
            "post_migration_doc_drift": post_mig_drift,
            "migration_state": self._state.get("migration"),
            "count": count,
            "actual_dim": actual_dim,
            "metadata": meta,
            "active_identity": get_active_embedding_identity(),
        }

    @staticmethod
    def _detect_registry_drift(
        current_reg: Dict[str, Dict[str, Any]],
        baseline_reg: Dict[str, Dict[str, Any]],
    ) -> Set[str]:
        """Return document IDs added or modified in current_reg relative to baseline_reg."""
        drifted: Set[str] = set()
        for did, rec in current_reg.items():
            base = baseline_reg.get(did)
            if base is None or base.get("doc_version") != rec.get("doc_version"):
                drifted.add(did)
        return drifted

    def _backup_persist_dir(self, tag: str) -> Path:
        """Create a filesystem backup of the current persist directory prior to migration."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_dir = self.persist_dir.parent / f"{self.persist_dir.name}_backup_{tag}_{ts}"
        shutil.copytree(self.persist_dir, backup_dir, dirs_exist_ok=True)
        logger.info(f"Created ChromaDB backup at '{backup_dir}'.")
        return backup_dir

    def _ensure_collection_compatibility(self, auto_migrate: bool = True) -> None:
        """Verify stored vectors match full active embedding identity, respecting explicit rollback pinning."""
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
        if self._state.get("rollback_pinned"):
            raise EmbeddingIdentityMismatchError(
                f"Collection '{self.collection_name}' is pinned from an explicit rollback and mismatches "
                f"active embedding settings [{reason_str}]. Automatic remigration is suppressed to avoid "
                "undoing rollback; update embedding settings to match the rolled-back collection or run "
                "explicit migration via `scripts/manage_migration.py migrate`."
            )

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

            # Ensure source collection's pre-migration registry is snapshotted before moving
            source_registry_snapshot = copy.deepcopy(self._registry)

            existing = self.collection.get(include=["documents", "metadatas"])
            all_ids = existing.get("ids") or []
            all_docs = existing.get("documents") or []
            all_metas = existing.get("metadatas") or []

            ids: List[str] = []
            docs: List[str] = []
            metas: List[Dict[str, Any]] = []
            for cid, doc_text, meta in zip(all_ids, all_docs, all_metas):
                clean_meta = dict(meta or {})
                if not self.is_chunk_active_version(clean_meta):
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

                registries = self._state.setdefault("collection_registries", {})
                registries[source_name] = source_registry_snapshot
                registries[target_name] = copy.deepcopy(source_registry_snapshot)

                self._state["previous_collection"] = source_name
                self._state["active_collection"] = target_name
                self._state["rollback_pinned"] = False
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
                self._save_registry(strict=False)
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

    def rollback_migration(
        self,
        preserve_newer_docs: bool = True,
        allow_discard_newer: bool = False,
    ) -> Dict[str, Any]:
        """Safely restore previous collection + matching document registry and pin rollback state."""
        with self._lock:
            prev_name = self._state.get("previous_collection")
            curr_name = self.collection_name
            if not prev_name:
                raise RuntimeError("No previous collection is recorded for rollback.")

            try:
                prev_col = self.client.get_collection(name=prev_name)
            except Exception as exc:
                raise RuntimeError(f"Previous collection '{prev_name}' is unavailable for rollback: {exc}") from exc

            prev_meta = dict(prev_col.metadata or {})
            prev_count = prev_col.count()
            prev_dim: Optional[int] = None
            if prev_count > 0:
                prev_dim = self._peek_collection_dim(prev_col, prev_meta)

            active_identity = get_active_embedding_identity()
            prev_compat_reasons = self._diff_embedding_identity(
                prev_meta,
                prev_dim if prev_count > 0 else None,
                active_identity,
            )
            prev_compatible = len(prev_compat_reasons) == 0

            registries = self._state.get("collection_registries") or {}
            if prev_name not in registries:
                raise UnsafeRollbackError(
                    f"Refusing unsafe rollback to '{prev_name}': no saved document registry snapshot exists for '{prev_name}'."
                )

            restored_registry = copy.deepcopy(registries[prev_name])
            drifted_doc_ids = self._detect_registry_drift(self._registry, restored_registry)

            preserved_newer_count = 0
            propagated_deleted_count = 0
            discarded_doc_ids: List[str] = []
            discarded_deleted_ids: List[str] = []

            superseded_set: Set[str] = set()
            for rec in self._registry.values():
                superseded_set.update(rec.get("superseded_doc_ids") or [])
            deleted_since_baseline = sorted(
                did for did in restored_registry
                if did not in self._registry and did not in superseded_set
            )

            if drifted_doc_ids:
                drifted_names = [self._registry[d].get("filename", d) for d in sorted(drifted_doc_ids)]
                if not prev_compatible and not allow_discard_newer:
                    raise UnsafeRollbackError(
                        f"Refusing unsafe rollback from '{curr_name}' to '{prev_name}': "
                        f"{len(drifted_doc_ids)} post-migration document(s) ({', '.join(drifted_names)}) "
                        f"cannot be preserved because active embedding settings do not match '{prev_name}' "
                        f"[{'; '.join(prev_compat_reasons)}]. Reconfigure matching embedding settings to re-embed "
                        "newer documents into the target collection, or pass --discard-newer explicitly."
                    )

                if preserve_newer_docs and prev_compatible and not allow_discard_newer:
                    # Carry newer/updated documents forward by re-embedding with prev_col's compatible model
                    embed_model = get_embeddings_model()
                    expected_dim = int(active_identity["embedding_dim"])
                    for did in sorted(drifted_doc_ids):
                        fetched = self.collection.get(where={"document_id": did}, include=["documents", "metadatas"])
                        f_docs = fetched.get("documents") or []
                        f_metas = fetched.get("metadatas") or []
                        f_ids = fetched.get("ids") or []
                        keep_rows = [
                            (cid, d_txt, dict(m or {}))
                            for cid, d_txt, m in zip(f_ids, f_docs, f_metas)
                            if self.is_chunk_active_version(m)
                        ]
                        if not keep_rows:
                            continue
                        new_vecs = embed_model.embed_documents([row[1] for row in keep_rows])
                        if any(len(v) != expected_dim for v in new_vecs):
                            raise UnsafeRollbackError(
                                f"Refusing rollback: re-embedding post-migration doc '{did}' produced mismatched dimension."
                            )
                        rec = dict(self._registry[did])
                        superseded_old = set(rec.get("superseded_doc_ids") or [])
                        # Remove prior chunks for this doc_id or its explicitly superseded old versions
                        for del_target in ({did} | superseded_old):
                            try:
                                prev_col.delete(where={"document_id": del_target})
                            except Exception:
                                pass
                            restored_registry.pop(del_target, None)
                        prev_col.upsert(
                            ids=[row[0] for row in keep_rows],
                            embeddings=new_vecs,
                            documents=[row[1] for row in keep_rows],
                            metadatas=[{**row[2], "chunk_status": "active"} for row in keep_rows],
                        )
                        restored_registry[did] = rec
                        preserved_newer_count += 1
                else:
                    # Explicit discard requested
                    discarded_doc_ids = sorted(drifted_doc_ids)

            if deleted_since_baseline:
                if not allow_discard_newer:
                    for del_did in deleted_since_baseline:
                        try:
                            prev_col.delete(where={"document_id": del_did})
                        except Exception:
                            pass
                        restored_registry.pop(del_did, None)
                        propagated_deleted_count += 1
                else:
                    discarded_deleted_ids = list(deleted_since_baseline)

            # Write durable rollback_in_progress state BEFORE writing registry so crash is recoverable on restart
            prev_mig_state = copy.deepcopy(self._state.get("migration") or {})
            registries[curr_name] = copy.deepcopy(self._registry)
            registries[prev_name] = copy.deepcopy(restored_registry)
            self._state["collection_registries"] = registries
            self._state["migration"] = {
                "status": "rollback_in_progress",
                "source_collection": curr_name,
                "target_collection": prev_name,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "error": None,
            }
            self._save_state()

            prev_in_mem_reg = copy.deepcopy(self._registry)
            try:
                self._registry = restored_registry
                self._save_registry(strict=True)
            except Exception as reg_exc:
                self._registry = prev_in_mem_reg
                self._state["migration"] = prev_mig_state
                self._save_state()
                raise RuntimeError(f"Rollback aborted before pointer switch due to registry save error: {reg_exc}") from reg_exc

            self._state["active_collection"] = prev_name
            self._state["previous_collection"] = curr_name
            self._state["rollback_pinned"] = True
            self._state["migration"] = {
                "status": "rolled_back",
                "source_collection": curr_name,
                "target_collection": prev_name,
                "started_at": prev_mig_state.get("started_at"),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error": None,
            }
            self._save_state()

            self.collection_name = prev_name
            self.collection = prev_col
            _notify_store_mutated(self.persist_dir, self.collection_name)

            logger.info(
                f"Rolled back active collection pointer '{curr_name}' -> '{prev_name}' "
                f"(docs={len(self._registry)}, preserved_newer={preserved_newer_count}, "
                f"propagated_deleted={propagated_deleted_count}, discarded_newer={discarded_doc_ids}, rollback_pinned=True)."
            )
            return {
                "active_collection": prev_name,
                "previous_collection": curr_name,
                "count": prev_col.count(),
                "restored_documents": len(self._registry),
                "preserved_newer_docs": preserved_newer_count,
                "propagated_deleted_docs": propagated_deleted_count,
                "discarded_newer_doc_ids": discarded_doc_ids,
                "discarded_deleted_doc_ids": discarded_deleted_ids,
                "rollback_pinned": True,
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
    # Recoverable Staged Document Replacement & Deletion (D6a)
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        documents: List[Document],
        doc_info: DocumentInfo,
        batch_size: int = 200,
    ) -> int:
        """Embed first, journal & stage versioned chunks, commit atomically, and recover cleanly on any fault."""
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

                # 2. Identify existing chunks & snapshot prior registry records before staging
                existing_ids_to_retire: List[str] = []
                old_records: Dict[str, Dict[str, Any]] = {}
                for d_id, meta in list(self._registry.items()):
                    if d_id == doc_info.document_id or meta.get("filename") == doc_info.filename:
                        existing_ids_to_retire.append(d_id)
                        old_records[d_id] = copy.deepcopy(meta)

                old_chroma_ids_set: Set[str] = set()
                for old_did in existing_ids_to_retire:
                    try:
                        found = self.collection.get(where={"document_id": old_did}, include=[])
                        old_chroma_ids_set.update(found.get("ids") or [])
                    except Exception:
                        pass
                try:
                    by_name = self.collection.get(where={"filename": doc_info.filename}, include=[])
                    old_chroma_ids_set.update(by_name.get("ids") or [])
                except Exception:
                    pass
                old_chroma_ids = sorted(old_chroma_ids_set)

                # 3. Prepare new version IDs & metadata + write-ahead journal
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
                doc_record = doc_info.model_dump()
                doc_record["doc_version"] = doc_version
                doc_record["superseded_doc_ids"] = sorted(
                    set(existing_ids_to_retire) - {doc_info.document_id}
                )

                journal = {
                    "status": "staging",
                    "new_doc_id": doc_info.document_id,
                    "new_version": doc_version,
                    "new_filename": doc_info.filename,
                    "new_record": doc_record,
                    "staged_chroma_ids": staged_chroma_ids,
                    "old_doc_ids": existing_ids_to_retire,
                    "old_chroma_ids": old_chroma_ids,
                    "old_records": old_records,
                }
                self._save_op_journal(journal)

                inserted_ids: List[str] = []
                prev_registry_backup = copy.deepcopy(self._registry)
                promoted = False
                committed = False

                try:
                    # 3a. Stage batches with chunk_status="staging" (old chunks untouched)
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

                    # 3b. Promote staged chunks BEFORE touching registry or retiring old chunks
                    # While _registry still references old doc_version, is_chunk_active_version hides new chunks
                    journal["status"] = "promoted_committing"
                    self._save_op_journal(journal)
                    for i in range(0, len(staged_chroma_ids), batch_size):
                        self.collection.update(
                            ids=staged_chroma_ids[i : i + batch_size],
                            metadatas=active_metadatas[i : i + batch_size],
                        )
                    promoted = True

                    # 3c. Atomically commit new registry entry BEFORE deleting old chunks
                    # So if _save_registry fails, old chunks remain 100% intact for rollback
                    for old_did in existing_ids_to_retire:
                        if old_did != doc_info.document_id and old_did in self._registry:
                            del self._registry[old_did]
                    self._registry[doc_info.document_id] = doc_record
                    self._save_registry(strict=True)
                    committed = True

                    journal["status"] = "committed_retire_pending"
                    self._save_op_journal(journal)
                    self._record_collection_registry_snapshot(self.collection_name)

                    # 3d. Retire superseded old chunks AFTER commit; defer GC to journal if delete fails
                    retire_set = [cid for cid in old_chroma_ids if cid not in set(staged_chroma_ids)]
                    retire_deferred = False
                    if retire_set:
                        try:
                            self.collection.delete(ids=retire_set)
                        except Exception as retire_exc:
                            retire_deferred = True
                            logger.warning(
                                f"Old chunk retirement deferred to journal for '{doc_info.filename}' "
                                f"(committed version={doc_version}; active visibility preserved): {retire_exc}"
                            )

                    if not retire_deferred:
                        self._clear_op_journal()
                    _notify_store_mutated(self.persist_dir, self.collection_name)

                    logger.info(
                        f"Successfully indexed {len(documents)} chunks for document {doc_info.filename} "
                        f"({doc_info.document_id}, version={doc_version})"
                    )
                    return len(documents)

                except Exception as stage_exc:
                    # Pre-commit fault only: roll back registry & clean staged/promoted new chunks
                    if not committed:
                        self._registry = prev_registry_backup
                        try:
                            self._save_registry(strict=False)
                        except Exception:
                            pass

                        cleanup_failed = False
                        if inserted_ids:
                            try:
                                self.collection.delete(ids=inserted_ids)
                            except Exception as cleanup_exc:
                                cleanup_failed = True
                                logger.error(f"Failed cleaning staged chunks after error: {cleanup_exc}")

                        if cleanup_failed:
                            journal["status"] = "rollback_cleanup_pending"
                            self._save_op_journal(journal)
                        else:
                            self._clear_op_journal()

                    _notify_store_mutated(self.persist_dir, self.collection_name)
                    logger.error(
                        f"Staged replacement aborted for '{doc_info.filename}' (promoted={promoted}); "
                        f"prior document version preserved: {stage_exc}"
                    )
                    raise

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
            self._save_registry(strict=False)
            self._record_collection_registry_snapshot(self.collection_name)
            self._clear_op_journal()
            _notify_store_mutated(self.persist_dir, self.collection_name)

    def delete_document(self, document_id: str) -> Tuple[bool, int]:
        """Delete a document and its superseded versions from ChromaDB and registry without deleting unrelated files."""
        with trace_span("vector_store.delete_document", {"document_id": document_id}):
            with self._lock:
                initial_count = self.collection.count()
                target_rec = self._registry.get(document_id) or {}
                ids_to_delete: Set[str] = {document_id}
                ids_to_delete.update(target_rec.get("superseded_doc_ids") or [])

                # Also remove any journaled superseded/staged chunks tied specifically to document_id
                journal = self._load_op_journal()
                if isinstance(journal, dict):
                    j_new = journal.get("new_doc_id")
                    j_old = set(journal.get("old_doc_ids") or [])
                    if j_new == document_id or document_id in j_old:
                        if j_new:
                            ids_to_delete.add(j_new)
                        ids_to_delete.update(j_old)
                        j_chroma_ids = list(journal.get("staged_chroma_ids") or []) + list(journal.get("old_chroma_ids") or [])
                        if j_chroma_ids:
                            try:
                                self.collection.delete(ids=j_chroma_ids)
                            except Exception as e:
                                logger.warning(f"Chroma journal chunk delete encountered: {e}")
                        self._clear_op_journal()

                for did in sorted(ids_to_delete):
                    try:
                        self.collection.delete(where={"document_id": did})
                    except Exception as e:
                        logger.warning(f"Chroma delete for document_id={did} encountered: {e}")

                new_count = self.collection.count()
                deleted_count = max(0, initial_count - new_count)

                removed_any = False
                for did in list(ids_to_delete):
                    if did in self._registry:
                        del self._registry[did]
                        removed_any = True

                if removed_any:
                    self._save_registry(strict=False)
                    self._record_collection_registry_snapshot(self.collection_name)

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
        """Return total number of active-version chunks visible to retrieval."""
        if not self._registry:
            return self.collection.count()
        fetched = self.collection.get(include=["metadatas"])
        metas = fetched.get("metadatas") or []
        return sum(1 for meta in metas if self.is_chunk_active_version(meta))

    def similarity_search_with_score(
        self,
        query: str,
        top_k: int = 4,
    ) -> List[Tuple[Document, float]]:
        """Retrieve most similar active-version chunks with cosine similarity score in [0.0, 1.0]."""
        with self._lock:
            total_chunks = self.collection.count()
            if total_chunks == 0:
                return []

            self._validate_runtime_embedding_compatibility()
            # Overfetch slightly when filtering out any unretired/staging chunks
            actual_k = min(max(top_k * 2, top_k), total_chunks)

            with trace_span("vector_store.similarity_search", {"query": query, "top_k": top_k}):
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
                    if not self.is_chunk_active_version(clean_meta):
                        continue
                    similarity = max(0.0, min(1.0, 1.0 - dist))
                    doc = Document(page_content=doc_text, metadata=clean_meta)
                    retrieved.append((doc, round(similarity, 4)))
                    if len(retrieved) >= top_k:
                        break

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
