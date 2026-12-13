# System Architecture & Retrieval Workflow

**Project:** Production RAG System with Telemetry & Evaluation  
**Version:** Hardened Unified Pipeline (v0.3.0)

---

## 1. Unified Architecture Overview

Both the running FastAPI/Streamlit application (`app/`) and the SQuAD v2.0 evaluation harness (`large_scale_rag_evaluation/`) execute through the **exact same shared retrieval, embedding, storage, and reranking modules** in `app/services/`:

```mermaid
flowchart TD
    subgraph Client ["Client & Security Boundary"]
        UI["Streamlit Dashboard (127.0.0.1:8501)<br/>User-supplied/env APP_ACCESS_TOKEN"]
        CORS["Explicit Origin CORS Middleware"]
        Auth["Bearer / X-API-Key Auth (require_api_auth)"]
        API["FastAPI REST API (127.0.0.1:8000)<br/>11 OpenAPI paths / 12 operations"]
    end

    subgraph Ingestion ["Bounded Streaming Ingestion & Chunking"]
        Ingest["ingestion.py<br/>Extension Check -> 64 KiB Bounded Streaming Temp File -> PDF/Text Limits"]
        Chunker["chunking.py<br/>RecursiveCharacterTextSplitter (size=800, overlap=150)"]
    end

    subgraph UnifiedRetrieval ["Unified Retrieval, Identity & Replacement Engine (app/services/)"]
        Embed["embeddings.py<br/>all-MiniLM-L6-v2 (384-d) | TimedOpenAIEmbeddings (timeout+retries) | Explicit Mock"]
        Chroma["vector_store.py<br/>ChromaDB Cosine HNSW + Full Embedding Identity + Staged Replacement + Versioned Migration"]
        BM25["hybrid_retrieval.py<br/>Synchronized BM25Manager (skips staging chunks; rebuilds via hooks)"]
        Fusion["hybrid_retrieval.py<br/>Linear Fusion / Reciprocal Rank Fusion (k=60)"]
        Rerank["reranker.py<br/>TinyBERT Cross-Encoder (strict mode, no silent downgrade)"]
        RetOrch["retrieval.py<br/>retrieve_with_breakdown + Combined Abstention Gate"]
    end

    subgraph Generation ["Grounded Synthesis & Telemetry"]
        RAG["rag.py<br/>Untrusted Delimiter Escaping + OpenAI (timeout/retries) / Mock LLM"]
        Telem["telemetry.py<br/>trace_span + Bounded query_audit.jsonl (authenticated)"]
        Heur["heuristic_eval.py<br/>Custom Lexical Overlap Scorers (Not External RAGAS)"]
    end

    Bench["large_scale_rag_evaluation/*.py"]

    UI -->|Bearer Token| CORS --> Auth --> API
    API --> Ingest --> Chunker --> Chroma
    Chroma -->|Mutation Hook| BM25
    Chroma --> Embed

    API --> RAG --> RetOrch
    Bench -->|Shared Imports| RetOrch
    RetOrch --> BM25 --> Fusion
    RetOrch --> Chroma --> Fusion
    Fusion --> Rerank --> RAG
    RAG --> Telem
    API --> Heur
```

---

## 2. Security Boundary, CORS, and Bounded Upload Controls

- **Authentication (`app/api/auth.py`):** All protected routes (`GET /diagnostics`, `/documents*`, `/query`, `/retrieval/compare`, `/evaluation/*`, `/benchmarks/squad`, `/telemetry/queries`) require `Authorization: Bearer <token>` or `X-API-Key: <token>` validated via constant-time `hmac.compare_digest` against `APP_ACCESS_TOKEN`. Unauthenticated `GET /health` reveals only liveness (`status`, `service`, `auth_enabled`). If `AUTH_ENABLED=true` and `APP_ACCESS_TOKEN` is unset, protected calls fail closed (`401`/`503`). Production mode (`APP_ENV=production`) rejects `AUTH_ENABLED=false` or tokens shorter than 16 characters.
- **Loopback Defaults:** Both FastAPI (`APP_HOST=127.0.0.1`) and Streamlit (`.streamlit/config.toml` `address="127.0.0.1"`) bind loopback by default. For Docker deployments, binding `0.0.0.0` inside the container should pair with loopback host port publishing (`127.0.0.1:8000:8000`) or an authenticating reverse proxy. Multi-user/network deployments require TLS termination, multi-tenant RBAC, and identity-provider authentication (not implemented here).
- **CORS (`app/main.py`, `app/config.py`):** Configured explicitly via `CORS_ALLOWED_ORIGINS` (default `http://127.0.0.1:8501,http://localhost:8501`) with `CORS_ALLOW_CREDENTIALS=false`. Wildcard `*` origins and invalid URLs fail Settings validation.
- **Bounded Upload Streaming (`app/services/ingestion.py`):** `read_upload_bounded_to_temp()` rejects invalid extensions before buffering, streams `UploadFile` in 64 KiB chunks into a staging temp file, aborts mid-stream with HTTP `413` if `MAX_UPLOAD_SIZE_MB` is exceeded, enforces `MAX_PDF_PAGES` (`200`) and `MAX_EXTRACTED_TEXT_CHARS` (`2,000,000`), and deletes staging files in `finally` blocks across all error paths.

---

## 3. Safe Document Replacement Lifecycle (M1)

`VectorStoreManager.add_chunks()` executes under a **process-local** `threading.RLock()` so concurrent threads within a single worker serialize cleanly (`uvicorn --workers 1`):
1. Parse, clean, chunk, and compute/validate **all** replacement embeddings before touching any existing document chunks or registry entries.
2. Upsert replacement chunks into ChromaDB with a unique `doc_version` ID prefix and `"chunk_status": "staging"` metadata. Both `similarity_search_with_score()` and `BM25Manager._rebuild_index()` exclude `"staging"` chunks.
3. If any batch upsert, count check, or promotion (`collection.update`) fails, delete only the newly inserted staging IDs and leave the original document chunks, registry entry, and BM25 index intact.
4. Promote staged chunks to `"chunk_status": "active"` **before** retiring old version chunk IDs (so even an abrupt interruption during promotion preserves the prior valid document version), persist `documents_registry.json` atomically (`os.replace`), and trigger BM25 invalidation hooks.
*(Persistence guarantee note: ChromaDB embeds SQLite + HNSW segment files without multi-collection distributed ACID transactions, and `threading.RLock()` does not synchronize across multiple OS worker processes; safety applies to single-process execution via embed-before-mutate staging + lock serialization.)*

---

## 4. Full Embedding Identity & Recoverable Versioned Migration (M2)

- **Persisted Identity (`get_active_embedding_identity()`):** ChromaDB collection metadata records 9 identity fields (`embedding_provider`, `embedding_model`, `embedding_model_revision`, `embedding_implementation_type`, `embedding_execution_mode` (`"real"` vs `"mock"`), `embedding_dim`, `embedding_normalize`, `preprocessing_version`, and `embedding_schema_version=2`). Queries and startups validate all 9 fields, preventing `mock` 384-d hash vectors, `sentence-transformers` 384-d vectors, and `openai` vectors from silently mixing.
- **Recoverable Migration & Rollback:** `migrate_collection_embeddings()` writes a timestamped filesystem backup, records `"status": "in_progress"` in `<collection>__state.json`, creates and populates a new versioned target collection (`<base>__v2_<id>`), verifies chunk count parity, document ID metadata preservation, and a live vector query probe, and **only then** switches the `active_collection` pointer atomically via `os.replace` while retaining `previous_collection` for instant rollback (`rollback_migration()`). On restart after an interrupted migration, `_recover_interrupted_migration_if_needed()` cleans up incomplete target collections without deleting the live `active_collection`.

---

## 5. End-to-End Query Execution, Abstention, and Telemetry

1. **Stage 1 Retrieval (`app/services/retrieval.py` -> `retrieve_with_breakdown`):** Queries synchronized `BM25Manager` (`top_k=20`) and ChromaDB MiniLM dense vectors (`top_k=20`), fuses via `RRF (k=60)` or linear blend, and reranks via strict `TinyBERT` cross-encoder (`ms-marco-TinyBERT-L-2-v2`).
2. **Combined Retrieval Abstention Gate (`M3`):** When `score_threshold > 0.0` (application default `SIMILARITY_SCORE_THRESHOLD=0.05`, selected strictly on 1k dev split), candidates must pass the cross-encoder threshold **and** satisfy minimum corroborating evidence (`max_dense_score >= 0.28` or `top1_lexical_coverage >= 0.20`). Queries failing either check short-circuit cleanly with `answer_status="retrieval_abstention"` before calling the LLM. Benchmarks pass `score_threshold=0.0` to evaluate pure ranking behavior without threshold truncation.
3. **Untrusted Context Framing & LLM Generation (`app/services/rag.py`):** Neutralizes `===` sequences inside chunk text before wrapping passages inside `=== BEGIN RETRIEVED CONTEXT (UNTRUSTED CONTENT) ===` delimiters, calls `ChatOpenAI` (explicit timeout + retries, strict `LLMProviderError` without silent mock fallback) or `DeterministicMockLLM`, and clearly distinguishes `retrieval_abstention`, `llm_abstention`, `answered_extractive_mock`, and `answered_llm`.
4. **Telemetry & Retention (`app/services/telemetry.py`):** Logs non-secret provider metadata, chunk utilization, and stage latencies to `data/telemetry/query_audit.jsonl`, enforcing `TELEMETRY_AUDIT_MAX_ENTRIES` (`2000`) rotation and regex redaction of secret keys/Bearer tokens.
