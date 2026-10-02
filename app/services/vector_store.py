"""Persistent ChromaDB vector store manager and document catalog."""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import DocumentInfo
from app.services.embeddings import get_embeddings_model
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.vector_store")


class VectorStoreManager:
    """Manages persistent vector storage in ChromaDB and tracks indexed documents."""

    def __init__(self):
        settings = get_settings()
        self.persist_dir = settings.CHROMA_PERSIST_DIR
        self.collection_name = settings.CHROMA_COLLECTION_NAME
        self.registry_file = self.persist_dir / "documents_registry.json"

        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Initialize Chroma persistent client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._load_registry()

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
            # Check for existing document by document_id or filename
            existing_id = None
            for d_id, meta in self._registry.items():
                if d_id == doc_info.document_id or meta.get("filename") == doc_info.filename:
                    existing_id = d_id
                    break

            if existing_id:
                logger.info(f"Duplicate document detected ({existing_id}). Replacing existing chunks.")
                self.delete_document(existing_id)

            # Generate embeddings
            embed_model = get_embeddings_model()
            texts = [doc.page_content for doc in documents]
            embeddings = embed_model.embed_documents(texts)

            # Format for Chroma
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

            # Upsert into Chroma
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            # Update registry
            self._registry[doc_info.document_id] = doc_info.model_dump()
            self._save_registry()

            logger.info(
                f"Successfully indexed {len(documents)} chunks for document {doc_info.filename} ({doc_info.document_id})"
            )
            return len(documents)

    def delete_document(self, document_id: str) -> Tuple[bool, int]:
        """Delete a document and its associated vector chunks from ChromaDB."""
        with trace_span("vector_store.delete_document", {"document_id": document_id}):
            # Find in registry or search in Chroma
            doc_info = self._registry.get(document_id)
            initial_count = self.collection.count()

            try:
                self.collection.delete(where={"document_id": document_id})
            except Exception as e:
                logger.warning(f"Chroma delete with where-filter encountered: {e}")

            # Also verify count difference
            new_count = self.collection.count()
            deleted_count = max(0, initial_count - new_count)

            # Remove from registry
            if document_id in self._registry:
                del self._registry[document_id]
                self._save_registry()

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
                # Cosine distance in Chroma is in [0, 2], where 0 is identical and 2 is opposite.
                # Convert to cosine similarity: sim = 1.0 - dist
                # Clip to [0.0, 1.0] for clean probability-like relevance scoring
                similarity = max(0.0, min(1.0, 1.0 - dist))

                doc = Document(page_content=doc_text, metadata=meta)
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
