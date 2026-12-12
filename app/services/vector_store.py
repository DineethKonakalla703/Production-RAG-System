"""Persistent ChromaDB vector store manager, schema migration, and document catalog."""

import json
import shutil
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Callable
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import DocumentInfo
from app.services.embeddings import get_embeddings_model
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.vector_store")

# Registry of callbacks invoked when a collection mutates (persist_dir_str, collection_name)
_mutation_hooks: List[Callable[[str, str], None]] = []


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
    """Raised when an existing Chroma collection's vector dimension mismatches active embeddings."""


class VectorStoreManager:
    """Manages persistent vector storage in ChromaDB and tracks indexed documents."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        auto_migrate: bool = True,
    ):
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir is not None else Path(settings.CHROMA_PERSIST_DIR)
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.registry_file = self.persist_dir / "documents_registry.json"

        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": settings.EMBEDDING_PROVIDER,
                "embedding_model": settings.EMBEDDING_MODEL,
                "embedding_dim": int(settings.EMBEDDING_DIM),
            },
        )
        self._load_registry()
        self._ensure_collection_compatibility(auto_migrate=auto_migrate)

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
        """Persist document registry to disk."""
        try:
            with open(self.registry_file, "w", encoding="utf-8") as f:
                json.dump(self._registry, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save document registry: {e}")

    def inspect_collection_embedding_state(self) -> Dict[str, Any]:
        """Inspect current Chroma collection vector dimension and stored metadata."""
        count = self.collection.count()
        meta = dict(self.collection.metadata or {})
        actual_dim: Optional[int] = None
        if count > 0:
            sample = self.collection.peek(1)
            embs = sample.get("embeddings")
            if embs is not None and len(embs) > 0:
                actual_dim = len(embs[0])
        return {
            "collection_name": self.collection_name,
            "count": count,
            "actual_dim": actual_dim,
            "metadata": meta,
        }

    def _backup_persist_dir(self, tag: str) -> Path:
        """Create a filesystem backup of the current persist directory prior to migration."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_dir = self.persist_dir.parent / f"{self.persist_dir.name}_backup_{tag}_{ts}"
        shutil.copytree(self.persist_dir, backup_dir, dirs_exist_ok=True)
        logger.info(f"Created ChromaDB backup at '{backup_dir}'.")
        return backup_dir

    def _ensure_collection_compatibility(self, auto_migrate: bool = True) -> None:
        """Verify stored vectors match active embedding model/dimension, migrating safely if mismatched."""
        settings = get_settings()
        state = self.inspect_collection_embedding_state()
        count = state["count"]
        actual_dim = state["actual_dim"]
        meta = state["metadata"]

        if count == 0 or actual_dim is None:
            return

        expected_dim = int(settings.EMBEDDING_DIM)
        recorded_model = meta.get("embedding_model")
        dim_mismatch = actual_dim != expected_dim
        model_mismatch = bool(recorded_model and recorded_model != settings.EMBEDDING_MODEL)

        if not dim_mismatch and not model_mismatch:
            return

        if not auto_migrate:
            raise EmbeddingDimensionMismatchError(
                f"Collection '{self.collection_name}' has {count} vectors with dim={actual_dim}, "
                f"model='{recorded_model}', incompatible with active model '{settings.EMBEDDING_MODEL}' (dim={expected_dim})."
            )

        logger.warning(
            f"Detected embedding incompatibility in '{self.collection_name}' "
            f"(stored dim={actual_dim}, model={recorded_model}; active dim={expected_dim}, model={settings.EMBEDDING_MODEL}). "
            "Starting safe backup and rebuild..."
        )
        self.migrate_collection_embeddings(backup_tag=f"{actual_dim}d")

    def migrate_collection_embeddings(self, backup_tag: str = "legacy") -> Dict[str, Any]:
        """Safely back up and rebuild the collection with the active embedding model."""
        settings = get_settings()
        backup_path = self._backup_persist_dir(backup_tag)

        existing = self.collection.get(include=["documents", "metadatas"])
        ids = existing.get("ids") or []
        docs = existing.get("documents") or []
        metas = existing.get("metadatas") or []

        embed_model = get_embeddings_model()
        new_embeddings = embed_model.embed_documents(docs) if docs else []
        if new_embeddings and len(new_embeddings[0]) != int(settings.EMBEDDING_DIM):
            actual = len(new_embeddings[0])
            logger.warning(
                f"Active embedding dimension ({actual}) differs from configured EMBEDDING_DIM ({settings.EMBEDDING_DIM})."
            )

        staging_name = f"{self.collection_name}__migrating"
        try:
            self.client.delete_collection(name=staging_name)
        except Exception:
            pass

        new_dim = len(new_embeddings[0]) if new_embeddings else int(settings.EMBEDDING_DIM)
        staging = self.client.create_collection(
            name=staging_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": settings.EMBEDDING_PROVIDER,
                "embedding_model": settings.EMBEDDING_MODEL,
                "embedding_dim": new_dim,
            },
        )
        if ids:
            batch_size = 200
            for i in range(0, len(ids), batch_size):
                staging.add(
                    ids=ids[i : i + batch_size],
                    embeddings=new_embeddings[i : i + batch_size],
                    documents=docs[i : i + batch_size],
                    metadatas=metas[i : i + batch_size],
                )

        if staging.count() != len(ids):
            raise RuntimeError(
                f"Migration verification failed: expected {len(ids)} chunks, got {staging.count()}."
            )

        # Replace legacy collection after staging verification succeeds
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": settings.EMBEDDING_PROVIDER,
                "embedding_model": settings.EMBEDDING_MODEL,
                "embedding_dim": new_dim,
            },
        )
        if ids:
            batch_size = 200
            for i in range(0, len(ids), batch_size):
                self.collection.add(
                    ids=ids[i : i + batch_size],
                    embeddings=new_embeddings[i : i + batch_size],
                    documents=docs[i : i + batch_size],
                    metadatas=metas[i : i + batch_size],
                )
        try:
            self.client.delete_collection(name=staging_name)
        except Exception:
            pass

        self._save_registry()
        _notify_store_mutated(self.persist_dir, self.collection_name)
        logger.info(
            f"Successfully migrated '{self.collection_name}' ({len(ids)} chunks) to dim={new_dim} "
            f"using '{settings.EMBEDDING_MODEL}'. Backup preserved at '{backup_path}'."
        )
        return {
            "migrated_chunks": len(ids),
            "new_dim": new_dim,
            "backup_path": str(backup_path),
            "embedding_model": settings.EMBEDDING_MODEL,
        }

    def add_chunks(
        self,
        documents: List[Document],
        doc_info: DocumentInfo,
    ) -> int:
        """Embed and add document chunks to ChromaDB, handling duplicates cleanly."""
        if not documents:
            return 0

        with trace_span(
            "vector_store.add_chunks",
            {"document_id": doc_info.document_id, "chunks_count": len(documents)},
        ):
            existing_id = None
            for d_id, meta in self._registry.items():
                if d_id == doc_info.document_id or meta.get("filename") == doc_info.filename:
                    existing_id = d_id
                    break

            if existing_id:
                logger.info(f"Duplicate document detected ({existing_id}). Replacing existing chunks.")
                self.delete_document(existing_id)

            embed_model = get_embeddings_model()
            texts = [doc.page_content for doc in documents]
            embeddings = embed_model.embed_documents(texts)

            ids = [
                doc.metadata.get("chunk_id", f"{doc_info.document_id}_chunk_{i}")
                for i, doc in enumerate(documents)
            ]
            metadatas = [
                {
                    "chunk_id": doc.metadata.get("chunk_id", ids[i]),
                    "document_id": doc_info.document_id,
                    "filename": doc_info.filename,
                    "chunk_index": int(doc.metadata.get("chunk_index", i)),
                    "total_chunks": int(len(documents)),
                    "start_char": int(doc.metadata.get("start_char", 0)),
                    "end_char": int(doc.metadata.get("end_char", len(doc.page_content))),
                }
                for i, doc in enumerate(documents)
            ]

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            self._registry[doc_info.document_id] = doc_info.model_dump()
            self._save_registry()
            _notify_store_mutated(self.persist_dir, self.collection_name)

            logger.info(
                f"Successfully indexed {len(documents)} chunks for document {doc_info.filename} ({doc_info.document_id})"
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
        if embeddings is None:
            embed_model = get_embeddings_model()
            embeddings = embed_model.embed_documents(texts)

        for i in range(0, len(ids), batch_size):
            self.collection.upsert(
                ids=ids[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                documents=texts[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )
        _notify_store_mutated(self.persist_dir, self.collection_name)
        return self.collection.count()

    def reset_collection(self) -> None:
        """Clear and recreate the current collection cleanly."""
        settings = get_settings()
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": settings.EMBEDDING_PROVIDER,
                "embedding_model": settings.EMBEDDING_MODEL,
                "embedding_dim": int(settings.EMBEDDING_DIM),
            },
        )
        self._registry = {}
        self._save_registry()
        _notify_store_mutated(self.persist_dir, self.collection_name)

    def delete_document(self, document_id: str) -> Tuple[bool, int]:
        """Delete a document and its associated vector chunks from ChromaDB."""
        with trace_span("vector_store.delete_document", {"document_id": document_id}):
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
        docs = []
        for d_id, data in self._registry.items():
            try:
                docs.append(DocumentInfo(**data))
            except Exception as e:
                logger.warning(f"Invalid registry entry {d_id}: {e}")
        return docs

    def count_chunks(self) -> int:
        """Return total number of vector chunks stored."""
        return self.collection.count()

    def similarity_search_with_score(
        self,
        query: str,
        top_k: int = 4,
    ) -> List[Tuple[Document, float]]:
        """Retrieve most similar chunks with cosine similarity score in [0.0, 1.0]."""
        total_chunks = self.collection.count()
        if total_chunks == 0:
            return []

        actual_k = min(top_k, total_chunks)

        with trace_span("vector_store.similarity_search", {"query": query, "top_k": actual_k}):
            embed_model = get_embeddings_model()
            query_embedding = embed_model.embed_query(query)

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
                similarity = max(0.0, min(1.0, 1.0 - dist))
                doc = Document(page_content=doc_text, metadata=meta or {})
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
