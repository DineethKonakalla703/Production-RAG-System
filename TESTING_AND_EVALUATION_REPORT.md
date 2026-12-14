# Testing & Evaluation Report

**Date:** December 14, 2026
**Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), 12 CPU cores, Python 3.12.14 (`.venv`), CPU PyTorch inference

---

## 1. Automated Test Suite Results (`pytest -v`)

All test executions isolate ChromaDB, uploads, evaluation outputs, and telemetry audit logs to temporary directories via `tests/conftest.py` so the live `data/chroma/` directory remains untouched.

| Execution Mode | Command | Result | Duration |
|---|---|---|---|
| **Complete Suite + Branch Coverage** | `pytest -v --cov=app --cov-branch` | **82 passed, 0 failed** | `89.73s` |
| **Model-Independent / Mocked Suite** | `pytest -v -m "not real_models"` | **64 passed, 18 deselected** | `56.82s` |
| **Real Neural Model Integration Suite** | `pytest -v -m "real_models"` | **18 passed, 64 deselected** | `51.25s` |
| **Streamlit Startup Smoke Check** | `streamlit.testing.v1.AppTest` | **Passed** (`0` exceptions, sidebar rendered) | `<5s` |
| **Live External OpenAI API** | *(No live API key used)* | **Pending credentials** | — |
| **Linux / WSL Verification** | `wsl --status` | **Inaccessible** (`Wsl/E_ACCESSDENIED`) | — |

### Production Code Coverage (`app/` Package Only, Tests & Scripts Excluded)

Measured via `pytest-cov` (`coverage.py` line+branch) during the full 82-test pass (`89.73s`):
- **Total Statements:** `2,708` | **Covered Statements:** `2,196` (**`81.09%`** statement coverage)
- **Total Branches:** `758` | **Covered Branches:** `497` (**`65.57%`** branch coverage; `155` partial)
- **Combined (`coverage.py` Stmt + Branch):** **`77.70%`** (`(2,196 + 497) / (2,708 + 758) = 2,693 / 3,466`)

### Regression Test Coverage by Audit Finding
- **H1 (API Auth & Loopback):** Unauthenticated `401` checks across all 11 protected route operations, `X-API-Key` validation, fail-closed `503` when `APP_ACCESS_TOKEN` is unset, `APP_ENV=production` token enforcement, public `/health` redaction, and `APP_HOST=127.0.0.1` default (`test_security_and_limits.py`, `test_api.py`).
- **M1 (Safe Document Replacement):** Successful replace, embedding failure preservation, parsing failure preservation, mid-batch partial upsert rollback, duplicate re-upload, concurrent multi-thread replacements, concurrent delete+replace, and BM25/dense parity (`test_replacement_and_migration.py`).
- **M2 (Embedding Identity & Recoverable Migration):** Mock-to-MiniLM 384-d collision detection (`EmbeddingIdentityMismatchError`), model revision change mismatch, failed migration preservation, `rollback_migration()`, crash/restart recovery from `"in_progress"` state, and legacy 128-d migration (`test_replacement_and_migration.py`, `test_unified_pipeline.py`).
- **M3 (Abstention & Prompt/Telemetry Safety):** OOD rejection with `answer_status="retrieval_abstention"`, valid answer preservation, delimiter `===` escaping, attribute redaction, and bounded telemetry log retention (`test_abstention_and_providers.py`).
- **L1 (Explicit CORS):** Configured origin acceptance, unauthorized origin rejection, and wildcard `*` / credential validation errors (`test_security_and_limits.py`).
- **L2 (Bounded Upload Limits):** Small upload, exact 1 MiB limit, mid-stream >1 MiB abort (`413`), invalid extension rejection before buffering, interrupted stream cleanup, malformed PDF & PDF page limit rejection, and zero leftover `.staging_*` files (`test_security_and_limits.py`).
- **L3 (OpenAI Embeddings Timeouts & Retries):** Mocked `request_timeout` + `max_retries` constructor inspection, timeout `504`, rate limit `503`, secret redaction, and document preservation (`test_abstention_and_providers.py`).
- **D6a (Op-Journaled Replacement & Single-Version Read Guard):** Fault injection across staging `upsert`, promotion `update`, pre-commit registry write (`_save_registry`), cleanup delete failure (`rollback_cleanup_pending`), and post-commit old-chunk retirement failure (`committed_retire_pending`), plus idempotent restart recovery and collision-safe multi-version `delete_document()` (`test_replacement_and_migration.py`).
- **D6b (Registry-Restoring Pinned Migration Rollback & CLI):** Consistent `collection` + `documents_registry.json` rollback, `rollback_pinned` suppression of restart remigration, preservation/re-embedding of compatible post-migration documents, deletion propagation across rollback, `rollback_in_progress` mid-rollback crash recovery, explicit `UnsafeRollbackError` refusal on incompatible newer documents, `--discard-newer` override, and `scripts/manage_migration.py` CLI (`test_replacement_and_migration.py`).
- **D7 (Early ASGI Auth & Streamed Chunked Upload Limits):** Raw ASGI verification proving unauthenticated `/documents/upload` aborts at `401` before `MultiPartParser.parse` or reading body frames, and chunked uploads without `Content-Length` abort mid-stream at HTTP `413` (`test_security_and_limits.py`).

---

## 2. Unified Retrieval-Only Benchmark Results (Re-Verified December 13, 2026)

### A. 1,000-Passage Dev Split (`retrieval_benchmark_results.csv`, `score_threshold=0.0`)
| Configuration | P@1 | Hit@5 | Recall@5 | MRR@10 | nDCG@5 | P50 Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 78.75% | 92.50% | 92.50% | 0.8496 | 0.8647 | 2.76 ms | 4.46 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 62.50% | 90.00% | 90.00% | 0.7483 | 0.7849 | 32.72 ms | 44.34 ms |
| C. Hybrid (Linear Fusion) | 81.25% | 97.50% | 97.50% | 0.8760 | 0.9010 | 32.93 ms | 42.21 ms |
| D. Hybrid + RRF (`k=60`) | 72.50% | 97.50% | 97.50% | 0.8202 | 0.8590 | 33.78 ms | 48.40 ms |
| **E. Hybrid + RRF + TinyBERT** | **85.00%** | **98.75%** | **98.75%** | **0.9135** | **0.9326** | 111.47 ms | 196.41 ms |

### B. 5,000-Passage Held-Out Split (`retrieval_benchmark_results_5k.csv`, `score_threshold=0.0`)
| Configuration | P@1 | Hit@5 | Recall@5 | MRR@10 | nDCG@5 | P50 Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 70.20% | 86.20% | 86.20% | 0.7723 | 0.7902 | 21.90 ms | 38.36 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 70.00% | 89.60% | 89.60% | 0.7865 | 0.8091 | 32.04 ms | 41.50 ms |
| C. Hybrid (Linear Fusion) | 77.40% | 90.60% | 90.60% | 0.8310 | 0.8489 | 58.02 ms | 82.17 ms |
| D. Hybrid + RRF (`k=60`) | 73.00% | 92.00% | 92.00% | 0.8127 | 0.8370 | 55.63 ms | 74.83 ms |
| **E. Hybrid + RRF + TinyBERT** | **77.40%** | **93.40%** | **93.40%** | **0.8485** | **0.8663** | 127.06 ms | 184.87 ms |

*(Note: Historical `b208939` baseline CSVs/JSONs are preserved in `large_scale_rag_evaluation/historical_baseline_b208939/`. Re-indexing `chroma_db_5k` cleanly under schema v2 shifted one approximate HNSW boundary query `q5k_eval_0372` from missing top-20 dense candidates to dense rank 1 (`0.3865`), lifting Linear Fusion from `77.20%` (`386/500`) to `77.40%` (`387/500`)—tying Config E on rank-1 precision at `58.02 ms` vs `127.06 ms` P50—while Config E retained top Hit@5 `93.40%` and MRR@10 `0.8485`.)*

---

## 3. Application-Level Abstention Evaluation (`abstention_mechanism_evaluation.csv`)

| Split & Role | Rule | Ans False Refusal | Ans Coverage | P@1 Before -> Effective After | Hit@5 -> Hit@4 Eff | MRR Before -> After | Adv SQuAD Abstain | OOD Abstain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1k_dev` (Threshold selection) | Legacy (`0.20`) | 8.75% (`7/80`) | 91.25% | 85.00% -> 78.75% | 98.75% -> 86.25% | 0.9135 -> 0.8250 | 20.0% (`4/20`) | — |
| `1k_dev` (Threshold selection) | **Calibrated (`0.05` + corr)** | **5.00%** (`4/80`) | **95.00%** | 85.00% -> **82.50%** | 98.75% -> **92.50%** | 0.9135 -> **0.8719** | 15.0% (`3/20`) | — |
| `fresh_2k_disjoint_heldout` | Legacy (`0.20`) | 12.00% (`24/200`) | 88.00% | 84.50% -> 77.50% | 98.00% -> 83.50% | 0.8991 -> 0.8021 | 22.0% (`11/50`) | 92.0% (`46/50`) |
| `fresh_2k_disjoint_heldout` | **Calibrated (`0.05` + corr)** | **10.00%** (`20/200`) | **90.00%** | 84.50% -> **79.00%** | 98.00% -> **86.50%** | 0.8991 -> **0.8221** | 18.0% (`9/50`) | **92.0%** (`46/50`) |
| `5k_regression_only` *(Examined)* | Legacy (`0.20`) | 9.20% (`46/500`) | 90.80% | 77.20% -> 72.80% | 93.20% -> 85.00% | 0.8465 -> 0.7827 | 4.0% (`4/100`) | — |
| `5k_regression_only` *(Examined)* | **Calibrated (`0.05` + corr)** | **5.80%** (`29/500`) | **94.20%** | 77.40% -> **75.00%** | 93.40% -> **87.60%** | 0.8485 -> **0.8057** | 3.0% (`3/100`) | — |

### Methodological & Verification Disclosures
- **Linear Fusion vs TinyBERT Trade-off:** On the 5,000-passage split, Linear Fusion (`77.40%` P@1, `58.02 ms` P50) ties full TinyBERT reranking (`77.40%` P@1, `127.06 ms` P50) at lower median latency (`Hit@5`: `90.60%` vs `93.40%`; `MRR@10`: `0.8310` vs `0.8485`).
- **Adversarial Abstention Decline (`22% -> 18%`):** On the fresh 2k held-out split, adversarial SQuAD unanswerable abstention dropped from `22.0%` (`11/50` legacy `0.20`) to `18.0%` (`9/50` calibrated `0.05`).
- **Verification Scope:** The 1k-dev threshold calibration procedure was not independently reproduced via an automated sweep script; fresh 2k abstention metrics were verified from aggregate CSV artifacts (`abstention_mechanism_evaluation.csv`, without saved per-query rows); and live OpenAI execution remains pending credentials.
