# Production RAG System with Telemetry & Evaluation

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange.svg)](https://www.trychroma.com/)
[![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2%20(384d)-blue.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Hybrid Search](https://img.shields.io/badge/Hybrid-BM25%20%2B%20RRF-blueviolet.svg)](https://github.com/dorianbrown/rank_bm25)
[![Cross--Encoder](https://img.shields.io/badge/Reranker-TinyBERT--L--2--v2-yellowgreen.svg)](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2)
[![Tests](https://img.shields.io/badge/Pytest-82%20Passed-brightgreen.svg)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A local, single-user **Retrieval-Augmented Generation (RAG)** service built with FastAPI, Streamlit, ChromaDB, synchronized Okapi BM25, Reciprocal Rank Fusion ($k=60$), `sentence-transformers/all-MiniLM-L6-v2` (384-d) embeddings, and `cross-encoder/ms-marco-TinyBERT-L-2-v2` reranking. Both the authenticated REST API and the SQuAD v2.0 retrieval benchmarks execute through the **same shared `app/services/` retrieval pipeline**.

---

## Key Features

* **Unified Multi-Stage Hybrid Retrieval & Reranking (`app/services/`):**
  * **Dense Vector Search:** Local `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) stored in ChromaDB (`hnsw:space=cosine`).
  * **Synchronized Lexical Search:** `BM25Okapi` index (`rank_bm25`) hooked to ChromaDB store mutations (`add_chunks`, `delete_document`, migrations, rollbacks) and excluding any unpromoted staging chunks.
  * **Reciprocal Rank Fusion (RRF) & Linear Fusion:** Combines dense and BM25 rank lists (`RRF_K=60`, `RETRIEVAL_CANDIDATE_POOL=20`).
  * **Cross-Encoder Reranker:** Strict `cross-encoder/ms-marco-TinyBERT-L-2-v2` scoring (`STRICT_MODEL_LOADING=true`, no silent fallback to lexical heuristics).
* **Security Boundary & Resource Limits:**
  * **Early ASGI Authentication & Streamed Body Bounds (`app/main.py`, `app/api/auth.py`):** `EarlyAuthAndBodyLimitMiddleware` checks Bearer / `X-API-Key` credentials (`hmac.compare_digest` against `APP_ACCESS_TOKEN`) **before** FastAPI/Starlette multipart parsing or reading streamed upload bodies (`401`/`503`), and enforces both `Content-Length` and chunked/streamed ASGI `receive()` byte limits (`413` on overshoot). Unauthenticated `GET /health` returns only liveness metadata.
  * **Loopback & Explicit CORS:** Defaults to `APP_HOST=127.0.0.1`, `.streamlit/config.toml` `address="127.0.0.1"`, explicit `CORS_ALLOWED_ORIGINS` (`http://127.0.0.1:8501,http://localhost:8501`), and `CORS_ALLOW_CREDENTIALS=false`.
  * **Bounded Streaming Uploads:** `read_upload_bounded_to_temp()` checks extensions before buffering, streams uploads in 64 KiB chunks into staging files, aborts mid-stream at `MAX_UPLOAD_SIZE_MB` (HTTP `413`), enforces `MAX_PDF_PAGES=200` and `MAX_EXTRACTED_TEXT_CHARS=2,000,000`, and removes staging files in `finally` blocks.
* **Data Integrity, Identity Validation & Recoverable Migration (`app/services/vector_store.py`):**
  * **Op-Journaled Staged Document Replacement (D6a):** Replacement documents are parsed, chunked, and embedded *before* touching existing chunks; batches stage under `"chunk_status": "staging"`, promote to `"active"`, commit `documents_registry.json` (`os.replace`) **before** retiring old version IDs, and record a durable write-ahead journal (`<collection>__op_journal.json`). `is_chunk_active_version()` guarantees at most one logical version is visible across ChromaDB and `BM25Manager` even if retirement fails or crashes (`committed_retire_pending` / `rollback_cleanup_pending`), while `delete_document()` removes all matching versions.
  * **Full 9-Field Embedding Identity:** Persists `embedding_provider`, `embedding_model`, `embedding_model_revision`, `embedding_implementation_type`, `embedding_execution_mode` (`"real"` vs `"mock"`), `embedding_dim`, `embedding_normalize`, `preprocessing_version`, and `embedding_schema_version=2`, preventing silent mixing of `mock` and `real` 384-d vectors.
  * **Versioned Migration, Registry Snapshot Rollback & Pinning (D6b):** `migrate_collection_embeddings()` builds and verifies a versioned collection (`<base>__v2_<id>`) while saving per-collection registry snapshots (`collection_registries`). `rollback_migration()` (or `scripts/manage_migration.py rollback`) restores both collection and registry, carries forward compatible post-migration documents or refuses unsafe rollbacks (`UnsafeRollbackError` unless `--discard-newer`), and sets `rollback_pinned=true` to stop restart settings from silently re-migrating. Locking is **process-local** (`threading.RLock()`, single-worker `--workers 1` only); distributed ACID transactions are not claimed.
* **Calibrated Abstention & Provider Integrity:**
  * **Combined Retrieval Abstention Gate (`app/services/retrieval.py`):** Applies `SIMILARITY_SCORE_THRESHOLD=0.05` (calibrated on 1k dev split) with semantic/lexical corroboration (`ABSTENTION_MIN_DENSE_SCORE=0.28` or `ABSTENTION_MIN_LEXICAL_OVERLAP=0.20`), returning `answer_status="retrieval_abstention"` cleanly for insufficient evidence.
  * **Strict OpenAI Timeouts & Redaction:** Both `ChatOpenAI` (`LLM_REQUEST_TIMEOUT_S=30.0`, `LLM_MAX_RETRIES=2`) and `TimedOpenAIEmbeddings` (`EMBEDDING_REQUEST_TIMEOUT_S=30.0`, `EMBEDDING_MAX_RETRIES=2`) fail explicitly with redacted error messages and zero silent fallback to mock providers.
* **Query Audit Telemetry (`app/services/telemetry.py`):**
  * Logs active providers, chunk scores, chunk utilization rates, and stage timings to `data/telemetry/query_audit.jsonl` (capped by `TELEMETRY_AUDIT_MAX_ENTRIES=2000`, served only via authenticated `GET /telemetry/queries`).

---

## System Architecture

```mermaid
flowchart TD
    subgraph Client ["Client & Security Boundary"]
        UI["Streamlit Dashboard (127.0.0.1:8501)"]
        CORS["Explicit Origin CORS Middleware"]
        Auth["Bearer / X-API-Key Auth (require_api_auth)"]
        API["FastAPI REST API (127.0.0.1:8000)"]
    end

    subgraph Ingestion ["Bounded Streaming Ingestion"]
        Ingest["ingestion.py (64 KiB Stream -> Temp File -> PDF/Text Limits)"]
        Chunk["chunking.py (Recursive Splitter: 800 / 150)"]
    end

    subgraph Retrieval ["Unified Retrieval & Migration Engine (app/services/)"]
        Embed["embeddings.py: MiniLM (384-d) / TimedOpenAI / Explicit Mock"]
        Chroma["vector_store.py: Staged Replacement + Identity + Versioned Migration"]
        BM25["hybrid_retrieval.py: Synchronized BM25Okapi"]
        RRF["hybrid_retrieval.py: RRF (k=60) / Linear Fusion"]
        TinyBERT["reranker.py: TinyBERT Cross-Encoder"]
        Orch["retrieval.py: retrieve_with_breakdown + Abstention Gate"]
    end

    subgraph Synthesis ["Generation & Telemetry"]
        RAG["rag.py: Escaped Context Delimiters + OpenAI / Mock LLM"]
        Audit["telemetry.py: Bounded query_audit.jsonl"]
        Heur["heuristic_eval.py: Custom Lexical Overlap Heuristics"]
    end

    Bench["large_scale_rag_evaluation/*.py"]

    UI -->|Bearer Token| CORS --> Auth --> API
    API --> Ingest --> Chunk --> Chroma
    Chroma -->|Mutation Hook| BM25
    Chroma --> Embed

    API --> RAG --> Orch
    Bench -->|Shared Imports| Orch
    Orch --> BM25 --> RRF
    Orch --> Chroma --> RRF
    RRF --> TinyBERT --> RAG
    RAG --> Audit
    API --> Heur
```

See [`ARCHITECTURE_AND_WORKFLOW.md`](ARCHITECTURE_AND_WORKFLOW.md) for detailed protocols and [`TESTING_AND_EVALUATION_REPORT.md`](TESTING_AND_EVALUATION_REPORT.md) for coverage and test breakdowns.

---

## Quickstart & Installation

### 1. Prerequisites
* Python 3.11 or 3.12

### 2. Setup Virtual Environment & Install Dependencies
```bash
git clone https://github.com/DineethKonakalla703/Production-RAG-System.git
cd Production-RAG-System

python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
# Optional dev tools (pytest + coverage):
pip install pytest-cov coverage
```

### 3. Neural Model Setup & Offline Caching
Default pretrained HuggingFace models and verified revisions tested in `.venv`:
* Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-d; tested revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`)
* Cross-encoder reranker: `cross-encoder/ms-marco-TinyBERT-L-2-v2` (tested revision `81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc`)

Pre-download to `~/.cache/huggingface/hub/` for offline execution:
```bash
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-TinyBERT-L-2-v2')"
```
To enforce strictly offline cache loading in restricted environments:
```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### 4. Environment Configuration
```bash
cp .env.example .env
# Generate a local API token and set APP_ACCESS_TOKEN in .env:
python -c "import secrets; print('APP_ACCESS_TOKEN=' + secrets.token_urlsafe(32))"
```
Key settings in `.env`:
* `APP_HOST=127.0.0.1` | `AUTH_ENABLED=true` | `APP_ACCESS_TOKEN=<strong-secret>`
* `CORS_ALLOWED_ORIGINS=http://127.0.0.1:8501,http://localhost:8501` | `CORS_ALLOW_CREDENTIALS=false`
* `EMBEDDING_PROVIDER=sentence-transformers` | `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` | `EMBEDDING_DIM=384`
* `RERANKER_PROVIDER=cross-encoder` | `RERANKER_MODEL=cross-encoder/ms-marco-TinyBERT-L-2-v2` | `STRICT_MODEL_LOADING=true`
* `SIMILARITY_SCORE_THRESHOLD=0.05` | `ABSTENTION_MIN_DENSE_SCORE=0.28` | `ABSTENTION_MIN_LEXICAL_OVERLAP=0.20`
* `LLM_PROVIDER=mock` (or `openai` with `OPENAI_API_KEY`) | `LLM_REQUEST_TIMEOUT_S=30.0` | `EMBEDDING_REQUEST_TIMEOUT_S=30.0`

Never commit `.env` or real API credentials.

---

## Running the Application & Deployment Scope

```bash
# Terminal 1: FastAPI Backend (loopback only)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Dashboard (uses APP_ACCESS_TOKEN from env or sidebar prompt)
streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

**Deployment Scope Note:** This application is built as a **local single-user engineering platform** (`uvicorn app.main:app --workers 1`). If deploying via Docker (binding `0.0.0.0` inside a container), publish only loopback host ports (`-p 127.0.0.1:8000:8000`) or place an authenticating HTTPS reverse proxy in front of it with an explicit request-body cap (for example, nginx `client_max_body_size 26m;` matching `MAX_UPLOAD_SIZE_MB=25` + framing overhead). Network-facing or multi-user deployments require TLS termination, multi-tenant authorization/RBAC, per-user rate limiting, and dedicated identity management (not implemented here).

### REST API Endpoints (11 OpenAPI Paths / 12 Operations)
| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | Public | Minimal liveness probe (`status`, `service`, `auth_enabled` only) |
| `GET` | `/diagnostics` | Required | Indexed counts & non-secret runtime configuration |
| `POST` | `/documents/upload` | Required | Bounded streaming upload (PDF/TXT/MD), staged indexing, BM25 sync |
| `GET` | `/documents` | Required | List indexed documents and metadata |
| `GET` | `/documents/{document_id}` | Required | Retrieve single document metadata |
| `DELETE` | `/documents/{document_id}` | Required | Delete document chunks from ChromaDB and invalidate BM25 |
| `POST` | `/query` | Required | Unified retrieval, abstention gate, grounded synthesis & citations |
| `POST` | `/retrieval/compare` | Required | Compare BM25, Dense, Hybrid RRF, and RRF + TinyBERT side-by-side |
| `POST` | `/evaluation/run` | Required | Run 60-item sample-document QA suite |
| `GET` | `/evaluation/results` | Required | Retrieve saved end-to-end evaluation JSON runs |
| `GET` | `/benchmarks/squad` | Required | Return saved SQuAD v2.0 retrieval benchmark CSVs & manifests |
| `GET` | `/telemetry/queries` | Required | Retrieve query audit logs and chunk utilization rates |

---

## Unified Retrieval Benchmark Results (SQuAD v2.0)

All retrieval benchmarks execute strictly through `app.services.retrieval.retrieve_with_breakdown` at `score_threshold=0.0` on Windows 11 (12 CPU cores, Python 3.12.14, CPU inference). **Methodological notes:** SQuAD questions were written against their source paragraphs (favoring lexical overlap), and each query designates a single primary gold passage (`ground_truth_passage_id`).

### 1. Small-Scale Dev Benchmark — 1,000 Unique Passages (SQuAD v2.0 Dev, 80 Answerable + 20 Unanswerable, Seed 42)
| Configuration | Precision@1 | Hit Rate@5 | Recall@5 | MRR@10 | nDCG@5 | Median (P50) | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 78.75% | 92.50% | 92.50% | 0.8496 | 0.8647 | 2.76 ms | 4.46 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 62.50% | 90.00% | 90.00% | 0.7483 | 0.7849 | 32.72 ms | 44.34 ms |
| C. Hybrid (Linear Fusion) | 81.25% | 97.50% | 97.50% | 0.8760 | 0.9010 | 32.93 ms | 42.21 ms |
| D. Hybrid + RRF (`k=60`) | 72.50% | 97.50% | 97.50% | 0.8202 | 0.8590 | 33.78 ms | 48.40 ms |
| **E. Hybrid + RRF + TinyBERT** | **85.00%** | **98.75%** | **98.75%** | **0.9135** | **0.9326** | 111.47 ms | 196.41 ms |

### 2. Held-Out 5,000-Passage Benchmark — 5,000 Unique Passages (SQuAD v2.0 Train, 500 Answerable + 100 Unanswerable, Seed 1042)
Verified **0 passage overlap** and **0 question overlap** with the 1,000-passage dev set; hyperparameters (`RRF k=60`, `RETRIEVAL_CANDIDATE_POOL=20`, `TOP_K=4`) were fixed prior to evaluation.

| Configuration | Precision@1 | Hit Rate@5 | Recall@5 | MRR@10 | nDCG@5 | Median (P50) | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 70.20% | 86.20% | 86.20% | 0.7723 | 0.7902 | 21.90 ms | 38.36 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 70.00% | 89.60% | 89.60% | 0.7865 | 0.8091 | 32.04 ms | 41.50 ms |
| C. Hybrid (Linear Fusion) | 77.40% | 90.60% | 90.60% | 0.8310 | 0.8489 | 58.02 ms | 82.17 ms |
| D. Hybrid + RRF (`k=60`) | 73.00% | 92.00% | 92.00% | 0.8127 | 0.8370 | 55.63 ms | 74.83 ms |
| **E. Hybrid + RRF + Cross-Encoder (TinyBERT)** | **77.40%** | **93.40%** | **93.40%** | **0.8485** | **0.8663** | 127.06 ms | 184.87 ms |

* **Statistical Significance & Trade-off ($N=500$):** Config E delivers a **+7.2 percentage-point gain in Precision@1 over BM25** (`77.40%` vs `70.20%`, McNemar $p = 0.000223$) and **+7.4 pp over Dense** ($p = 0.001838$), with **93.40% Hit Rate@5**. However, **Linear Fusion (`77.40%` P@1, `58.02 ms` P50) ties Config E on rank-1 precision at less than half the median latency (`127.06 ms`)**; cross-encoder reranking primarily improves deeper recall/ranking (`Hit@5` `93.40%` vs `90.60%`, `MRR@10` `0.8485` vs `0.8310`).
* **Baseline Preservation & Linear Fusion Shift (`77.20% -> 77.40%`):** Prior `b208939` baseline CSVs/JSONs remain preserved under [`large_scale_rag_evaluation/historical_baseline_b208939/`](large_scale_rag_evaluation/historical_baseline_b208939/). Re-indexing `chroma_db_5k` cleanly under schema v2 caused one approximate HNSW boundary query (`q5k_eval_0372`, `"Who was William Goetz's father-in-law?"`, gold `squad5k_p_03039`) to surface at dense rank 1 (`0.3865` vs missing top-20 previously), lifting its Linear Fusion score from `0.5467` (rank 2) to `0.6933` (rank 1) and shifting Config C from `386/500 (77.20%)` to `387/500 (77.40%)`.

### 3. Application-Level Abstention Evaluation (`large_scale_rag_evaluation/evaluate_abstention.py`)
Threshold parameters (`threshold=0.05`, `min_dense=0.28` or `min_lex=0.20`) were selected strictly on the 1k dev set and validated on a **fresh disjoint 2,000-passage held-out split** (`200` answerable, `50` adversarial SQuAD unanswerable, `50` out-of-domain unanswerable, frozen prior to execution; 0 overlap with 1k and 5k):
* **Fresh 2k Disjoint Held-Out (`threshold=0.20` legacy vs `0.05 + corroboration`):**
  * Answerable false-refusal rate dropped from **12.00% (`24/200`) -> 10.00% (`20/200`)**, increasing effective application P@1 from **77.50% -> 79.00%** (pre-abstention ranking P@1: `84.50%`).
  * **Out-of-domain (OOD) abstention:** **92.00% (`46/50`)**.
  * **Adversarial entity-matched SQuAD unanswerable abstention:** Declined from **22.00% (`11/50`)** at legacy threshold `0.20` to **18.00% (`9/50`)** at calibrated `0.05` (`3.00%` `3/100` on 5k regression run, confirming retrieval scores alone cannot reliably decline all entity-matched unanswerable questions).
  * **Verification Disclosures:** The 1k-dev threshold calibration procedure (`0.05` + corroboration) was not independently reproduced via an automated sweep script; fresh 2k abstention figures were verified from aggregate CSV artifacts (`abstention_mechanism_evaluation.csv`, without per-query rows); and live OpenAI execution remains pending API credentials.

See [`BENCHMARK_REPRODUCTION_GUIDE.md`](BENCHMARK_REPRODUCTION_GUIDE.md) for reproduction scripts and exact metric tables.

---

## Migration & Rollback Instructions

Manage embedding migrations and rollbacks cleanly via the administrative CLI (`scripts/manage_migration.py`):

```bash
# Inspect active collection identity, state pointers, rollback pin, and post-migration drift
python scripts/manage_migration.py status

# Perform explicit backup + versioned migration (clears any prior rollback pin)
python scripts/manage_migration.py migrate --tag manual

# Safe rollback: restores previous collection + matching document registry, carries newer compatible docs forward,
# pins rollback_pinned=true to suppress automatic restart remigration, or refuses with UnsafeRollbackError
python scripts/manage_migration.py rollback

# Explicit override if post-migration docs cannot be re-embedded under target settings
python scripts/manage_migration.py rollback --discard-newer
```

1. **Inspect Collection Identity:** `scripts/manage_migration.py status` (or `VectorStoreManager(auto_migrate=False).inspect_collection_embedding_state()`) reports the 9 persisted embedding identity fields, `<collection>__state.json`, and any `post_migration_doc_drift`.
2. **Controlled Versioned Migration:** `migrate` writes a timestamped filesystem backup (`<persist_dir>_backup_<tag>_<utc>`), populates and verifies a new versioned collection (`<base>__v2_<id>`), snapshots `collection_registries`, switches `<collection>__state.json` atomically via `os.replace`, invalidates `BM25Manager`, and retains `previous_collection`.
3. **Registry-Safe Pinned Rollback:** Reconfigure `.env` to match `previous_collection`'s embedding identity (if post-migration documents need re-embedding into the prior collection) and run `rollback`. Both the active collection pointer and `documents_registry.json` restore together, post-migration additions are preserved by re-embedding into the target collection when compatible, and `rollback_pinned=true` prevents restarting with old settings from silently re-migrating back. Unsafe rollbacks that would silently drop newer documents raise `UnsafeRollbackError` unless `--discard-newer` is explicitly passed.
4. **Crash Recovery:** On startup after an interrupted migration (`status == "in_progress"`) or replacement (`<base>__op_journal.json`), `_recover_interrupted_migration_if_needed()` and `_recover_interrupted_replacement_if_needed()` keep valid committed state intact and clean up incomplete staging or pending retirement chunks automatically.

---

## Automated Tests & Production Coverage

Executed cleanly on Windows 11 / Python 3.12.14 (`pytest -v --cov=app --cov-branch`, isolated temp storage protecting `data/chroma/`):
* **Full Regression Suite:** **`82 passed, 0 failed`** in `89.73s` (`pytest -v --cov=app --cov-branch`)
  * Model-independent unit & mocked provider tests (`pytest -v -m "not real_models"`): **64 passed** in `56.82s`
  * Real pretrained neural model integration tests (`pytest -v -m "real_models"`): **18 passed** in `51.25s`
  * Streamlit startup smoke test (`streamlit.testing.v1.AppTest`): **passed** (0 exceptions)
* **Production Code Coverage (`app/` only, tests excluded):**
  * **Statements:** **81.09%** (`2,196 / 2,708` statements covered)
  * **Branches:** **65.57%** (`497 / 758` branches covered)
  * **Combined (`coverage.py` line + branch):** **77.70%** (`(2,196 + 497) / (2,708 + 758) = 2,693 / 3,466`)

---

## Remaining Limitations

1. **Live OpenAI Generation Pending Credentials:** Live `openai` API calls were not benchmarked; `ChatOpenAI` and `TimedOpenAIEmbeddings` timeout/retry/redaction paths are verified via mocked failure tests.
2. **Offline QA Track Uses Heuristics:** End-to-end sample-document scoring in mock mode (`scripts/run_evaluation.py`) uses `DeterministicMockLLM` and custom lexical heuristics (`app/services/heuristic_eval.py`)—not official `ragas` metrics.
3. **Adversarial Entity-Matched Unanswerables (Finding M3 Partially Fixed):** While calibrated retrieval gating achieves `92.00%` (`46/50`) OOD rejection and cuts answerable false refusals (`12.00% -> 10.00%` on fresh 2k held-out), entity-matched SQuAD v2.0 unanswerables decline at only `18.00%` (`9/50`) because TinyBERT scores topical paragraph relevance rather than predicate entailment.
4. **Windows-Only Execution of Real-Model Runs Here:** WSL (`Wsl/E_ACCESSDENIED`) was inaccessible in this runtime environment; Linux real-model execution was not re-run locally.
5. **Single-User Local Process Scope:** Protected via shared `APP_ACCESS_TOKEN`, loopback binding, process-local `threading.RLock()` (`--workers 1`), and single-node ChromaDB SQLite persistence (no multi-process locking, distributed ACID transactions, or multi-tenant RBAC).

---

## License
MIT License — see [`LICENSE`](LICENSE).
