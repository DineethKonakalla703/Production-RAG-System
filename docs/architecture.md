# Production RAG System — Architecture & Design Specification

## 1. System Overview

The **Production RAG System with Telemetry & Evaluation** is a local single-user Retrieval-Augmented Generation platform engineered so both the authenticated FastAPI/Streamlit application (`app/`) and the SQuAD v2.0 retrieval benchmarks (`large_scale_rag_evaluation/`) execute through the **same unified retrieval, embedding, storage, and reranking services**.

See [`ARCHITECTURE_AND_WORKFLOW.md`](../ARCHITECTURE_AND_WORKFLOW.md) for the complete architecture diagram, endpoint list, security boundary, replacement staging protocol, and versioned migration state machine.

---

## 2. Ingestion & Resource Bounds (`app/services/ingestion.py`)

- **Supported Formats:** `.pdf`, `.txt`, `.md`, `.markdown` (default max size `MAX_UPLOAD_SIZE_MB=25`).
- **Bounded Streaming & Cleanup:** `read_upload_bounded_to_temp()` validates extension before buffering, streams uploads in 64 KiB chunks into staging temp files, aborts immediately with HTTP `413` if oversized, enforces `MAX_PDF_PAGES=200` and `MAX_EXTRACTED_TEXT_CHARS=2,000,000`, and deletes staging files in `finally` blocks across all error paths.
- **Cross-Platform Path Traversal Defense:** `sanitize_filename()` normalizes both `/` and `\` separators prior to basename stripping.
- **Chunking Strategy:** `RecursiveCharacterTextSplitter` with `CHUNK_SIZE=800` and `CHUNK_OVERLAP=150`.

---

## 3. Unified Retrieval, Replacement & Identity Safety (`app/services/`)

1. **Learned Dense Embeddings (`embeddings.py`):** Uses `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) by default; `TimedOpenAIEmbeddings` configures `request_timeout` and `max_retries` with secret-redacted `EmbeddingProviderError` propagation; `DeterministicMockEmbeddings` is strictly opt-in (`EMBEDDING_PROVIDER=mock`).
2. **Vector Store (`vector_store.py`):** Enforces 9-field embedding identity metadata (`provider`, `model`, `revision`, `implementation_type`, `execution_mode`, `dim`, `normalize`, `preprocessing_version`, `schema_version=2`), stages replacement chunks under `RLock` before retiring superseded versions, and performs versioned collection migrations with atomic state pointers and rollback retention.
3. **Synchronized BM25 & Hybrid RRF (`hybrid_retrieval.py`):** `BM25Manager` ignores `"staging"` chunks and invalidates automatically on ChromaDB mutations.
4. **Cross-Encoder Reranking (`reranker.py`):** Loads `cross-encoder/ms-marco-TinyBERT-L-2-v2` strictly (`STRICT_MODEL_LOADING=True`).

---

## 4. Security Boundary, Abstention & Telemetry

- **Authentication & CORS:** Protected endpoints require `Authorization: Bearer <token>` or `X-API-Key: <token>` (`hmac.compare_digest` against `APP_ACCESS_TOKEN`); loopback host binding (`127.0.0.1`) and explicit `CORS_ALLOWED_ORIGINS` (`CORS_ALLOW_CREDENTIALS=false`) are enforced by default. Unauthenticated `GET /health` exposes only liveness status.
- **Combined Retrieval Abstention Gate (`retrieval.py`):** Applies calibrated `SIMILARITY_SCORE_THRESHOLD=0.05` alongside minimum semantic (`max_dense_score >= 0.28`) or lexical (`top1_lexical_coverage >= 0.20`) corroboration to reduce false refusals on valid queries while filtering out-of-domain queries. Note: retrieval gating does not solve entity-matched SQuAD adversarial unanswerables, which require downstream LLM/entailment checks.
- **Prompt Framing & Telemetry (`rag.py`, `telemetry.py`):** Neutralizes `===` sequences in untrusted passages inside delimited context blocks and bounds `data/telemetry/query_audit.jsonl` to `TELEMETRY_AUDIT_MAX_ENTRIES=2000` behind authenticated `/telemetry/queries`.
