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

- **Early ASGI Authentication & Bounded Streamed Bodies (`app/main.py`, `app/api/auth.py`):** `EarlyAuthAndBodyLimitMiddleware` runs before FastAPI dependency injection and `MultiPartParser.parse` so unauthenticated HTTP requests to protected routes (`GET /diagnostics`, `/documents*`, `/query`, `/retrieval/compare`, `/evaluation/*`, `/benchmarks/squad`, `/telemetry/queries`) return `401`/`503` via `verify_raw_auth_headers()` (`hmac.compare_digest` against `APP_ACCESS_TOKEN`) **before** any multipart or JSON body is buffered or parsed. For mutating routes (`POST`, `PUT`, `PATCH`), the middleware also rejects oversized `Content-Length` headers and bounds streamed/chunked ASGI `receive()` bodies mid-stream (`MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 256 KiB` framing headroom for `/documents/upload`; `2 MiB` for JSON mutations), returning HTTP `413` cleanly even when FastAPI form parsing intercepts exceptions. Unauthenticated `GET /health` reveals only liveness (`status`, `service`, `auth_enabled`). Production mode (`APP_ENV=production`) rejects `AUTH_ENABLED=false` or tokens shorter than 16 characters.
- **Loopback & Reverse-Proxy Limits:** Both FastAPI (`APP_HOST=127.0.0.1`) and Streamlit (`.streamlit/config.toml` `address="127.0.0.1"`) bind loopback by default. For Docker deployments, binding `0.0.0.0` inside the container should pair with loopback host port publishing (`127.0.0.1:8000:8000`) or an authenticating TLS reverse proxy with matching body limits (e.g., nginx `client_max_body_size 26m;`). Multi-user/network deployments require TLS termination, multi-tenant RBAC, and identity-provider authentication (not implemented here).
- **CORS (`app/main.py`, `app/config.py`):** Outer `CORSMiddleware` (wrapping `EarlyAuthAndBodyLimitMiddleware` so CORS headers apply on `OPTIONS`, `401`, and `413` responses) enforces explicit `CORS_ALLOWED_ORIGINS` (default `http://127.0.0.1:8501,http://localhost:8501`) with `CORS_ALLOW_CREDENTIALS=false`.
- **Bounded File Streaming (`app/services/ingestion.py`):** `read_upload_bounded_to_temp()` rejects invalid extensions before buffering, streams `UploadFile` in 64 KiB chunks into a staging temp file, enforces exact `MAX_UPLOAD_SIZE_MB`, `MAX_PDF_PAGES` (`200`), and `MAX_EXTRACTED_TEXT_CHARS` (`2,000,000`), and deletes staging files in `finally` blocks across all error paths.

---

## 3. Recoverable Document Replacement Lifecycle (M1 / D6a)

`VectorStoreManager.add_chunks()` executes under a **process-local** `threading.RLock()` (`uvicorn --workers 1` only) paired with a durable write-ahead journal (`<collection>__op_journal.json`) and single-version read filtering (`is_chunk_active_version()`):
1. **Embed Before Mutate & Stage:** Parse, clean, chunk, and compute/validate **all** replacement embeddings before touching existing chunks or `_registry`; write `op_journal` (`status="staging"`), then upsert chunks with a fresh `doc_version` ID prefix and `"chunk_status": "staging"`.
2. **Promote & Commit-Before-Retire:** Advance journal to `"promoted_committing"` and update staged chunks to `"chunk_status": "active"`. Because `is_chunk_active_version()` requires both `chunk_status == "active"` and `doc_version` matching `_registry[doc_id]`, newly promoted chunks remain hidden while `_registry` still references the old version. Atomically commit `documents_registry.json` (`_save_registry(strict=True)` via `os.replace`) **before** deleting old version chunks.
3. **Fault Recovery & Deferred Retirement:** Any failure during staging, promotion, or registry commit leaves old chunks 100% intact on disk, rolls back `_registry`, and deletes the new chunks (or writes `"rollback_cleanup_pending"` if cleanup fails). Once registry commit succeeds, the journal records `"committed_retire_pending"`; if retiring old chunks fails, single logical version visibility across ChromaDB and `BM25Manager` is already preserved and `_recover_interrupted_replacement_if_needed()` completes old-chunk garbage collection on restart.
4. **Multi-Version Delete:** `delete_document()` deletes chunks matching both `document_id` and `filename` across ChromaDB so superseded versions never linger.
*(Persistence guarantee note: ChromaDB embeds SQLite + HNSW segment files without distributed ACID transactions across multiple OS processes; single-process locking applies to `--workers 1` execution.)*

---

## 4. Full Embedding Identity, Versioned Migration & Registry Rollback (M2 / D6b)

- **Persisted Identity (`get_active_embedding_identity()`):** ChromaDB collection metadata records 9 identity fields (`embedding_provider`, `embedding_model`, `embedding_model_revision`, `embedding_implementation_type`, `embedding_execution_mode` (`"real"` vs `"mock"`), `embedding_dim`, `embedding_normalize`, `preprocessing_version`, and `embedding_schema_version=2`), preventing `mock`, `sentence-transformers`, and `openai` vectors from silently mixing.
- **Recoverable Migration:** `migrate_collection_embeddings()` writes a timestamped backup, snapshots `collection_registries[source_name]`, builds and verifies `<base>__v2_<id>`, and switches `<collection>__state.json` atomically (`os.replace`) while clearing any prior `rollback_pinned` flag.
- **Registry-Safe Pinned Rollback (`scripts/manage_migration.py rollback`):** `rollback_migration()` restores both `active_collection` and the matching snapshot in `documents_registry.json`, carries forward post-migration documents via re-embedding when runtime config matches the rollback target collection, raises `UnsafeRollbackError` instead of silently dropping newer documents unless `--discard-newer` is specified, and sets `rollback_pinned=true` so restarting with mismatched settings refuses automatic remigration (`EmbeddingIdentityMismatchError`) rather than silently undoing the rollback.

---

## 5. End-to-End Query Execution, Abstention, and Telemetry

1. **Stage 1 Retrieval (`app/services/retrieval.py` -> `retrieve_with_breakdown`):** Queries synchronized `BM25Manager` (`top_k=20`) and ChromaDB MiniLM dense vectors (`top_k=20`), fuses via `RRF (k=60)` or linear blend, and reranks via strict `TinyBERT` cross-encoder (`ms-marco-TinyBERT-L-2-v2`).
2. **Combined Retrieval Abstention Gate (`M3`):** When `score_threshold > 0.0` (application default `SIMILARITY_SCORE_THRESHOLD=0.05`, selected strictly on 1k dev split), candidates must pass the cross-encoder threshold **and** satisfy minimum corroborating evidence (`max_dense_score >= 0.28` or `top1_lexical_coverage >= 0.20`). Queries failing either check short-circuit cleanly with `answer_status="retrieval_abstention"` before calling the LLM. Benchmarks pass `score_threshold=0.0` to evaluate pure ranking behavior without threshold truncation.
3. **Untrusted Context Framing & LLM Generation (`app/services/rag.py`):** Neutralizes `===` sequences inside chunk text before wrapping passages inside `=== BEGIN RETRIEVED CONTEXT (UNTRUSTED CONTENT) ===` delimiters, calls `ChatOpenAI` (explicit timeout + retries, strict `LLMProviderError` without silent mock fallback) or `DeterministicMockLLM`, and clearly distinguishes `retrieval_abstention`, `llm_abstention`, `answered_extractive_mock`, and `answered_llm`.
4. **Telemetry & Retention (`app/services/telemetry.py`):** Logs non-secret provider metadata, chunk utilization, and stage latencies to `data/telemetry/query_audit.jsonl`, enforcing `TELEMETRY_AUDIT_MAX_ENTRIES` (`2000`) rotation and regex redaction of secret keys/Bearer tokens.
