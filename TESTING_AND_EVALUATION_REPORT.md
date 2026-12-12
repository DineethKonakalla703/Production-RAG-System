# Testing & Evaluation Report

**Date:** December 12, 2026  
**Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), 12 CPU cores, Python 3.12.14 (`.venv`), CPU PyTorch inference

---

## 1. Automated Test Suite Results (`pytest -v`)

Executed after final code edits:
**Result:** **`45 passed, 0 failed` in `31.60s`** (`pytest -v`)

### Test Classification Breakdown

| Category | Test Files / Functions | Count | Mode / Conditions |
|---|---|---:|---|
| **Unit Tests (Offline / Deterministic)** | `test_config.py` (5), `test_chunking.py` (4), `test_ingestion.py` (4 unit), `test_evaluation.py` (4 metric unit tests), `test_advanced_features.py` (audit log, BM25 tokenization, custom heuristic scoring, EM, heuristic judge), `test_rag.py::test_format_context_prompt_marks_untrusted`, `test_unified_pipeline.py::test_explicit_mock_embeddings_and_strict_failure` | 24 | Pure unit checks; offline |
| **Integration Tests (Real ChromaDB + Real `all-MiniLM-L6-v2` + Real `TinyBERT` + Mock LLM)** | `test_ingestion.py::test_ingest_and_duplicate_replacement`, `test_retrieval.py` (3), `test_rag.py` (3), `test_evaluation.py::test_full_evaluation_run`, `test_advanced_features.py::test_cross_encoder_reranker`, `test_api.py` (5), `test_unified_pipeline.py` (real MiniLM dimensions, ChromaDB 128d->384d migration with backup, BM25 add/delete sync, 5-strategy pipeline consistency, `/retrieval/compare` & invalid uploads) | 19 | Real ChromaDB, real local neural embeddings (`all-MiniLM-L6-v2`), real `TinyBERT` cross-encoder; `DeterministicMockLLM` |
| **Mocked Provider Failure Tests** | `test_unified_pipeline.py::test_cross_encoder_strict_failure_no_silent_fallback`, `test_unified_pipeline.py::test_openai_failure_raises_without_silent_mock_fallback` | 2 | Mocked model load failure & OpenAI timeout confirming zero silent fallback |
| **Live External Provider Tests (OpenAI API)** | *None executed* | 0 | **Pending:** `OPENAI_API_KEY` not configured in environment; live OpenAI results are NOT fabricated |

### Cross-Platform Verification
- `sanitize_filename()` in [app/services/ingestion.py](app/services/ingestion.py) now splits on both `/` and `\` characters prior to filename sanitization, fixing the Linux failure on `..\\..\\boot.ini` (`test_sanitize_filename_traversal` passes).
- [large_scale_rag_evaluation/index_benchmark.py](large_scale_rag_evaluation/index_benchmark.py) now uses a portable cross-platform RAM/RSS probe supporting Windows (`GlobalMemoryStatusEx` / `GetProcessMemoryInfo`), Linux (`/proc/meminfo` / `resource`), and macOS (`resource`).

---

## 2. ChromaDB Backup & Migration Verification

- Legacy `data/chroma/` collection (`rag_documents`) previously contained **9 chunks at 128 dimensions** (from legacy mock hash embeddings).
- Backed up cleanly to `data/chroma_backup_128d_20261212/` and `data/chroma_backup_128d_20261212_065138/`.
- Rebuilt via `VectorStoreManager` using `sentence-transformers/all-MiniLM-L6-v2`.
- Verified post-migration state: `count = 9`, `actual_dim = 384`, `embedding_model = "sentence-transformers/all-MiniLM-L6-v2"`, all 3 document entries preserved in `documents_registry.json`.

---

## 3. Unified Retrieval-Only Benchmark Results (SQuAD v2.0 via `app.services.retrieval`)

### A. 1,000-Passage Benchmark (SQuAD v2.0 Dev, 80 Answerable + 20 Unanswerable, Seed 42)
- **Indexing:** 1,000 passages in `32.429 s` (`32.39 p/s`, Chroma disk `14.32 MB`, BM25 build `0.142 s`, Process RSS `770.32 MB`).

| Configuration | P@1 | Hit@5 | Recall@5 | MRR@10 | nDCG@5 | P50 Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 78.75% | 92.50% | 92.50% | 0.8496 | 0.8647 | 3.89 ms | 6.59 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 62.50% | 90.00% | 90.00% | 0.7483 | 0.7849 | 35.52 ms | 58.08 ms |
| C. Hybrid (Linear Fusion) | 81.25% | 97.50% | 97.50% | 0.8760 | 0.9010 | 45.06 ms | 60.26 ms |
| D. Hybrid + RRF (`k=60`) | 72.50% | 97.50% | 97.50% | 0.8202 | 0.8590 | 40.01 ms | 53.82 ms |
| **E. Hybrid + RRF + TinyBERT** | **85.00%** | **98.75%** | **98.75%** | **0.9135** | **0.9326** | 161.35 ms | 244.24 ms |

* Statistical Significance ($N=80$): Config E vs Dense P@1 McNemar $p = 0.00004$, MRR Wilcoxon $p = 0.000035$. Config E vs BM25 P@1 McNemar $p = 0.3323$ (11 wins vs. 6 losses; underpowered at $N=80$).

### B. Held-Out 5,000-Passage Benchmark (SQuAD v2.0 Train, 500 Answerable + 100 Unanswerable, Seed 1042)
- **Disjoint Verification:** 0 overlapping passage hashes and 0 overlapping questions with the 1k dev set.
- **Indexing:** 5,000 passages in `157.989 s` (`33.49 p/s`, Chroma disk `38.29 MB`, BM25 build `0.785 s`, Process RSS `676.09 MB`).

| Configuration | P@1 | Hit@5 | Recall@5 | MRR@10 | nDCG@5 | P50 Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 70.20% | 86.20% | 86.20% | 0.7723 | 0.7902 | 26.04 ms | 47.71 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 70.00% | 89.60% | 89.60% | 0.7865 | 0.8091 | 26.33 ms | 33.91 ms |
| C. Hybrid (Linear Fusion) | 77.20% | 90.60% | 90.60% | 0.8300 | 0.8482 | 51.18 ms | 73.02 ms |
| D. Hybrid + RRF (`k=60`) | 73.00% | 92.00% | 92.00% | 0.8121 | 0.8365 | 49.87 ms | 70.08 ms |
| **E. Hybrid + RRF + TinyBERT** | **77.40%** | **93.40%** | **93.40%** | **0.8485** | **0.8663** | 147.99 ms | 266.06 ms |

* Statistical Significance ($N=500$):
  * Config E vs BM25: P@1 McNemar $p = 0.000223$ (64 vs. 28); Hit@5 $p = 0.000001$; MRR Wilcoxon $p < 10^{-6}$.
  * Config E vs Dense: P@1 McNemar $p = 0.001838$ (86 vs. 49); Hit@5 $p = 0.006609$; MRR Wilcoxon $p = 0.000119$.
  * Config E vs Hybrid RRF: P@1 McNemar $p = 0.040872$ (64 vs. 42).

### C. Separate Unanswerable Abstention Evaluation (Config E)
* **1k Dev Set (20 unanswerable):** Threshold `0.2` abstention = `20.0%` (`4/20`), false refusal on answerables = `8.75%` (`7/80`), Mann-Whitney U $p = 0.5103$.
* **5k Held-Out Set (100 unanswerable):** Threshold `0.2` abstention = `4.0%` (`4/100`), false refusal on answerables = `9.20%` (`46/500`), Mann-Whitney U $p = 0.9674$.

---

## 4. End-to-End 60-Item Sample QA Suite (Mock LLM + Unified MiniLM + TinyBERT)

Run ID: `eval_20261212_070758_a2ecf5` (`scripts/run_evaluation.py --top-k 4`)
* Active Providers: `embedding_model="sentence-transformers/all-MiniLM-L6-v2"`, `reranker_model="cross-encoder/ms-marco-TinyBERT-L-2-v2"`, `llm_provider="mock"`, `evaluation_mode="custom_heuristics_offline"`.
* Metrics: Doc/Passage Precision@k `86.67%`, Hit Recall@k `88.33%`, MRR `0.8750`, Exact Match (mock LLM factual) `86.27%`, Custom Heuristic Faithfulness `99.44%`, Insufficient-Context Accuracy `100.00%`, Avg Retrieval `85.78 ms`, Avg Total `86.19 ms`.
