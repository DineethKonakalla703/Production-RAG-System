# Implementation Changelog — Resume Verification & Pipeline Unification

**Date:** December 12, 2026  
**Objective:** Resolve inconsistencies between the running FastAPI/Streamlit application, SQuAD v2.0 benchmark scripts, test reliability, and documentation.

---

## 1. Unified Retrieval & Embedding Pipeline (Phase 2)

| File | Change Summary |
|---|---|
| `app/config.py` | Set `EMBEDDING_PROVIDER="sentence-transformers"`, `EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"`, `EMBEDDING_DIM=384`, `RERANKER_PROVIDER="cross-encoder"`, `RERANKER_MODEL="cross-encoder/ms-marco-TinyBERT-L-2-v2"`, `RRF_K=60`, `RETRIEVAL_CANDIDATE_POOL=20`, and `STRICT_MODEL_LOADING=True` as unified defaults. Added OpenAI timeout/retry controls. |
| `app/services/embeddings.py` | Implemented `SentenceTransformerEmbeddings` (local-cache-first load + HuggingFace download fallback, L2-normalized 384-d outputs, no silent fallback to mock hashes). Retained `DeterministicMockEmbeddings` solely for explicit `EMBEDDING_PROVIDER="mock"` offline tests. |
| `app/services/vector_store.py` | Added collection embedding compatibility checks (`actual_dim` and `embedding_model`), automatic timestamped backups + verified staging-collection migration (`migrate_collection_embeddings`), `add_passages_batch()` for unified benchmark ingestion, and collection mutation hooks (`register_store_mutation_hook`). |
| `app/services/hybrid_retrieval.py` | Parameterized `BM25Manager` by `VectorStoreManager`, subscribed to mutation hooks so BM25 automatically invalidates/rebuilds on document add/delete/reset, added single-document IDF safeguard, standardized `tokenize_for_bm25` (`len(w) > 1`), added corpus-hash-checked cache load/save, and implemented `linear_hybrid_search` alongside `hybrid_search` (RRF `k=60`). |
| `app/services/reranker.py` | Enforced strict `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L-2-v2")` loading (`RerankerModelLoadError`) when `STRICT_MODEL_LOADING=True`, prevented silent downgrade to word-overlap heuristics, clamped logits prior to sigmoid, and kept `"heuristic"` / `"none"` strictly opt-in. |
| `app/services/retrieval.py` | Unified `retrieve_with_breakdown`, `retrieve_relevant_chunks`, and `compare_retrieval_strategies` across all 5 retrieval modes (`bm25_only`, `dense_only`, `hybrid_linear`, `hybrid_rrf`, `hybrid_rrf_rerank`). |
| `.env` & `.env.example` | Updated defaults to learned 384-d MiniLM embeddings and TinyBERT cross-encoder reranking while keeping `LLM_PROVIDER=mock` for keyless local testing. |

---

## 2. LLM Error Handling & Honest Heuristic Labeling (Phase 3 & Instruction 4–5)

| File | Change Summary |
|---|---|
| `app/services/rag.py` | Added `LLMProviderError` with HTTP status mapping (`504` timeout, `503` rate limit/missing key, `502` auth/API failure), passed explicit `timeout` and `max_retries` to `ChatOpenAI`, eliminated silent fallback to `DeterministicMockLLM` on OpenAI errors, and recorded active provider metadata in responses and telemetry logs. |
| `app/services/heuristic_eval.py` | Replaced misleading `app/services/ragas_eval.py` module with clearly labeled custom lexical/token-overlap heuristics (`heuristic_faithfulness`, `heuristic_answer_relevance`, `heuristic_context_precision`, `heuristic_context_recall`). |
| `app/services/evaluation.py` | Updated open-ended judge to fail loudly via `LLMProviderError` on OpenAI failures rather than silently falling back; explicitly labeled offline fallback as lexical heuristic; persisted `llm_provider`, `embedding_model`, `reranker_model`, and `evaluation_mode` in evaluation run outputs. |
| `app/models/schemas.py` | Replaced misleading `ragas_*` / `avg_llm_judge_score` schema fields with `heuristic_*` / `avg_open_ended_score` and added provider metadata fields on `QueryResponse` and `EvaluationRunResult`. |
| `app/services/telemetry.py` | Recorded `provider_info` (`llm_provider`, `llm_model`, `embedding_model`, `reranker_model`) in `data/telemetry/query_audit.jsonl`. |

---

## 3. API Routes & Streamlit Dashboard (Phase 5)

| File | Change Summary |
|---|---|
| `app/api/routes.py` | Mounted `POST /retrieval/compare` and `GET /benchmarks/squad`; translated `LLMProviderError`, `EmbeddingModelLoadError`, and `RerankerModelLoadError` into explicit HTTP 502/503/504 responses. |
| `frontend/streamlit_app.py` | Displayed active embedding model/dimension, reranker model, LLM provider/model, and RRF settings in the sidebar; added live **Retrieval Strategy Compare** view; separated **Retrieval-Only SQuAD v2.0 Benchmarks** from **End-to-End Application QA Suite**; replaced all misleading RAGAS labels with explicit custom heuristic disclosures. |

---

## 4. Benchmark Unification, Cross-Platform Fixes & Tests (Phases 4 & 6)

| File | Change Summary |
|---|---|
| `app/services/ingestion.py` | Fixed `sanitize_filename()` to normalize both `/` and `\` separators across Windows and POSIX/Linux systems. |
| `large_scale_rag_evaluation/index_benchmark.py` | Refactored to use `app.services.*` directly, replaced Windows-only `ctypes` memory logic with cross-platform Windows/Linux/macOS memory tracking, and added `--scale small|medium_5k`. |
| `large_scale_rag_evaluation/run_retrieval_benchmark.py` | Removed duplicate BM25/Dense/RRF/TinyBERT logic and refactored to invoke `app.services.retrieval.retrieve_with_breakdown` exclusively; added Wilson/bootstrap CIs, McNemar/Wilcoxon tests, `nDCG@5`, and separate unanswerable abstention metrics. |
| `large_scale_rag_evaluation/prepare_5k_benchmark.py` | Added script building a disjoint 5,000-passage, 600-query (500 answerable + 100 unanswerable) held-out benchmark from SQuAD v2.0 train split (`seed=1042`) with verified 0 overlap against the 1k dev benchmark. |
| `tests/test_unified_pipeline.py`, `tests/test_config.py`, `tests/test_advanced_features.py` | Added tests for real 384-d MiniLM embeddings, strict model failures, 128-d -> 384-d ChromaDB migration with backup verification, BM25 synchronization on add/delete, 5-strategy pipeline parity, `/retrieval/compare`, invalid/empty uploads, and mocked OpenAI timeout handling without silent fallback. |
| `.gitignore` & Workspace Cleanup | Moved 16 personal interview prep and internal audit files out of the working tree to `../rag_system_personal_archive/` without rewriting Git history, and added `.gitignore` exclusions for personal artifacts, backups, and 5k vector caches. |
