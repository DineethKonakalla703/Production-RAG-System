# Production RAG System with Telemetry & Evaluation

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange.svg)](https://www.trychroma.com/)
[![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2%20(384d)-blue.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Hybrid Search](https://img.shields.io/badge/Hybrid-BM25%20%2B%20RRF-blueviolet.svg)](https://github.com/dorianbrown/rank_bm25)
[![Cross--Encoder](https://img.shields.io/badge/Reranker-TinyBERT--L--2--v2-yellowgreen.svg)](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2)
[![Tests](https://img.shields.io/badge/Pytest-45%20Passed-brightgreen.svg)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An engineering-focused **Retrieval-Augmented Generation (RAG)** service built with FastAPI, Streamlit, ChromaDB, synchronized Okapi BM25, Reciprocal Rank Fusion ($k=60$), `sentence-transformers/all-MiniLM-L6-v2` (384-d) embeddings, and `cross-encoder/ms-marco-TinyBERT-L-2-v2` reranking. Both the live REST API and the SQuAD v2.0 retrieval benchmarks execute through the **same shared `app/services/` retrieval pipeline**.

---

## Key Features

* **Unified Multi-Stage Hybrid Retrieval & Reranking (`app/services/`):**
  * **Dense Vector Search:** Local `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) stored in ChromaDB (`hnsw:space=cosine`) with automatic dimension validation and safe backup/migration.
  * **Synchronized Lexical Search:** `BM25Okapi` index (`rank_bm25`) hooked to ChromaDB store mutations so document uploads/deletions refresh lexical search automatically.
  * **Reciprocal Rank Fusion (RRF):** Combines dense and BM25 rank lists with $k=60$ across a 20-candidate pool (`RETRIEVAL_CANDIDATE_POOL=20`).
  * **Cross-Encoder Reranker:** Strict `cross-encoder/ms-marco-TinyBERT-L-2-v2` scoring (silent fallback to weak heuristics disabled by default via `STRICT_MODEL_LOADING=true`).
* **Strict Provider & Model Integrity:**
  * OpenAI synthesis (`LLM_PROVIDER=openai`) configures explicit request timeouts (`LLM_REQUEST_TIMEOUT_S=30.0`) and retries (`LLM_MAX_RETRIES=2`), raising HTTP 502/503/504 errors on failure instead of silently switching to mock responses.
  * Keyless `LLM_PROVIDER=mock` (`DeterministicMockLLM`) and `EMBEDDING_PROVIDER=mock` (`DeterministicMockEmbeddings`) remain available strictly as explicitly configured offline testing options.
* **Telemetry & Strategy Inspection:**
  * Structured query audit logging (`data/telemetry/query_audit.jsonl`) tracking active provider/model metadata, chunk scores, chunk utilization rates, and stage timings.
  * Side-by-side 4-way retrieval comparison endpoint (`POST /retrieval/compare`) and Streamlit UI view.
* **Security & Cross-Platform Defensive Ingestion:**
  * Cross-platform filename traversal sanitization (`/` and `\`), upload size limits (`MAX_UPLOAD_SIZE_MB=25`), untrusted context boundary framing, and zero-chunk abstention gating.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Client ["Client & API"]
        UI["Streamlit UI (frontend/streamlit_app.py)"]
        API["FastAPI Backend (app/api/routes.py)"]
    end

    subgraph Ingestion ["Defensive Ingestion"]
        Ingest["ingestion.py (Cross-Platform Path Sanitization + PDF/TXT/MD)"]
        Chunk["chunking.py (Recursive Splitter: 800 / 150)"]
    end

    subgraph Retrieval ["Unified Retrieval & Reranking (app/services/)"]
        Embed["embeddings.py: all-MiniLM-L6-v2 (384-d)"]
        Chroma["vector_store.py: ChromaDB Cosine HNSW"]
        BM25["hybrid_retrieval.py: Synchronized BM25Okapi"]
        RRF["hybrid_retrieval.py: RRF (k=60) / Linear Fusion"]
        TinyBERT["reranker.py: TinyBERT Cross-Encoder"]
        Orch["retrieval.py: retrieve_with_breakdown"]
    end

    subgraph Synthesis ["Generation & Telemetry"]
        RAG["rag.py: Grounded Prompt + OpenAI / Explicit Mock"]
        Audit["telemetry.py: query_audit.jsonl"]
        Heur["heuristic_eval.py: Custom Lexical Overlap Heuristics"]
    end

    Bench["large_scale_rag_evaluation/*.py"]

    UI --> API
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

See [`ARCHITECTURE_AND_WORKFLOW.md`](ARCHITECTURE_AND_WORKFLOW.md) for detailed component specifications.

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
```

### 3. Neural Model Setup (`all-MiniLM-L6-v2` & `TinyBERT`)
On first startup (or during `index_benchmark.py`), `sentence-transformers` downloads and caches:
* `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense embeddings, ~90 MB)
* `cross-encoder/ms-marco-TinyBERT-L-2-v2` (cross-encoder reranker, ~18 MB)

Once cached in `~/.cache/huggingface/hub/`, both models load directly from the local HuggingFace cache so offline environments run without network access. Pre-cache manually if deploying offline:
```bash
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-TinyBERT-L-2-v2')"
```

### 4. Environment Configuration
```bash
cp .env.example .env
```
Key environment variables:
* `EMBEDDING_PROVIDER`: `sentence-transformers` (default), `openai`, or `mock`
* `EMBEDDING_MODEL`: `sentence-transformers/all-MiniLM-L6-v2` (384-d)
* `RERANKER_PROVIDER`: `cross-encoder` (default), `heuristic`, or `none`
* `RERANKER_MODEL`: `cross-encoder/ms-marco-TinyBERT-L-2-v2`
* `STRICT_MODEL_LOADING`: `true` (raises explicit error if neural models fail to load)
* `LLM_PROVIDER`: `mock` (offline extractive testing default) or `openai` (requires `OPENAI_API_KEY`)
* `LLM_REQUEST_TIMEOUT_S`: `30.0` | `LLM_MAX_RETRIES`: `2`

Never commit `.env` or real API credentials.

---

## Running the Application

```bash
# Terminal 1: FastAPI Backend (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Dashboard (http://localhost:8501)
streamlit run frontend/streamlit_app.py
```

### REST API Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Health status, indexed counts, active embedding/reranker/LLM configuration |
| `POST` | `/documents/upload` | Upload PDF, TXT, or Markdown; chunk, embed (384-d), and sync BM25 + ChromaDB |
| `GET` | `/documents` | List indexed documents and metadata |
| `DELETE` | `/documents/{document_id}` | Delete document chunks from ChromaDB and invalidate BM25 |
| `POST` | `/query` | Unified retrieval + grounded answer synthesis + citations + latencies |
| `POST` | `/retrieval/compare` | Side-by-side comparison of BM25, Dense, Hybrid RRF, and RRF + TinyBERT |
| `POST` | `/evaluation/run` | Run 60-item sample-document QA suite |
| `GET` | `/evaluation/results` | Retrieve saved end-to-end evaluation JSON runs |
| `GET` | `/benchmarks/squad` | Return saved SQuAD v2.0 retrieval-only benchmark summaries & abstention metrics |
| `GET` | `/telemetry/queries` | Retrieve query audit logs and chunk utilization rates |

---

## Unified Retrieval Benchmark Results (SQuAD v2.0)

All retrieval benchmarks below execute strictly through `app.services.retrieval.retrieve_with_breakdown` on Windows 11 (12 CPU cores, CPU inference). Retrieval metrics exclude unanswerable queries (evaluated separately below).

### 1. Small-Scale Benchmark — 1,000 Unique Passages (SQuAD v2.0 Dev, 80 Answerable + 20 Unanswerable, Seed 42)
| Configuration | Precision@1 | Hit Rate@5 | Recall@5 | MRR@10 | nDCG@5 | Median (P50) | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 78.75% | 92.50% | 92.50% | 0.8496 | 0.8647 | 3.89 ms | 6.59 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 62.50% | 90.00% | 90.00% | 0.7483 | 0.7849 | 35.52 ms | 58.08 ms |
| C. Hybrid (Linear Fusion) | 81.25% | 97.50% | 97.50% | 0.8760 | 0.9010 | 45.06 ms | 60.26 ms |
| D. Hybrid + RRF (`k=60`) | 72.50% | 97.50% | 97.50% | 0.8202 | 0.8590 | 40.01 ms | 53.82 ms |
| **E. Hybrid + RRF + TinyBERT** | **85.00%** | **98.75%** | **98.75%** | **0.9135** | **0.9326** | 161.35 ms | 244.24 ms |

* 95% Wilson CI (Config E): P@1 `[75.59%, 91.21%]`, Hit@5 `[93.25%, 99.78%]`.
* On $N=80$, Config E significantly outperforms Dense on P@1 (McNemar $p = 4.0 \times 10^{-5}$), while the P@1 gain over BM25 (11 wins vs. 6 losses) is not statistically significant ($p = 0.3323$).

### 2. Held-Out 5,000-Passage Benchmark — 5,000 Unique Passages (SQuAD v2.0 Train, 500 Answerable + 100 Unanswerable, Seed 1042)
Verified **0 passage overlap** and **0 question overlap** with the 1,000-passage dev benchmark. **All pipeline hyperparameters (`RRF k=60`, `RETRIEVAL_CANDIDATE_POOL=20`, `TOP_K=4`) were fixed prior to running this benchmark—this dataset was not used for parameter tuning and serves strictly as a held-out evaluation.**

| Configuration | Precision@1 | Hit Rate@5 | Recall@5 | MRR@10 | nDCG@5 | Median (P50) | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. BM25 Only | 70.20% | 86.20% | 86.20% | 0.7723 | 0.7902 | 26.04 ms | 47.71 ms |
| B. Dense Only (`all-MiniLM-L6-v2`) | 70.00% | 89.60% | 89.60% | 0.7865 | 0.8091 | 26.33 ms | 33.91 ms |
| C. Hybrid (Linear Fusion) | 77.20% | 90.60% | 90.60% | 0.8300 | 0.8482 | 51.18 ms | 73.02 ms |
| D. Hybrid + RRF (`k=60`) | 73.00% | 92.00% | 92.00% | 0.8121 | 0.8365 | 49.87 ms | 70.08 ms |
| **E. Hybrid + RRF + TinyBERT** | **77.40%** | **93.40%** | **93.40%** | **0.8485** | **0.8663** | 147.99 ms | 266.06 ms |

* **Key Improvement Over BM25:** Configuration E delivers a **7.2 percentage-point improvement in Precision@1 over BM25** (`77.40%` vs. `70.20%`, exact McNemar $p = 0.000223$) and a **7.2 percentage-point gain in Hit Rate@5** (`93.40%` vs. `86.20%`, $p = 1.0 \times 10^{-6}$).
* 95% Wilson CI (Config E, $N=500$): P@1 `[73.53%, 80.85%]`, Hit@5 `[90.88%, 95.26%]`.
* Paired statistical significance (Config E, $N=500$):
  * vs. BM25 (Config A): P@1 exact McNemar $p = 0.000223$ (64 vs. 28 discordant pairs); Hit@5 $p = 1.0 \times 10^{-6}$; MRR@10 Wilcoxon $p < 10^{-6}$.
  * vs. Dense (Config B): P@1 exact McNemar $p = 0.001838$ (86 vs. 49 discordant pairs); Hit@5 $p = 0.006609$; MRR@10 Wilcoxon $p = 0.000119$.
  * vs. Hybrid RRF (Config D): P@1 exact McNemar $p = 0.040872$ (64 vs. 42 discordant pairs).

### 3. Unanswerable Query Abstention Analysis (Evaluated Separately)
SQuAD v2.0 unanswerables are topically matched adversarial questions sharing entities with indexed paragraphs. At `SIMILARITY_SCORE_THRESHOLD=0.2` using Config E top-1 cross-encoder probabilities:
* **1k Dev Set (20 unanswerable):** 20.0% threshold abstention rate (`4/20`), 8.75% false refusal rate on answerables (`7/80`).
* **5k Held-Out Set (100 unanswerable):** 4.0% threshold abstention rate (`4/100`), 9.2% false refusal rate on answerables (`46/500`).
* **Takeaway:** Retrieval score gating filters out-of-domain queries cleanly, whereas topic-matched unanswerable questions require downstream LLM contextual abstention rather than a similarity cutoff alone.

See [`BENCHMARK_REPRODUCTION_GUIDE.md`](BENCHMARK_REPRODUCTION_GUIDE.md) for exact commands.

---

## End-to-End Sample Suite (Custom Heuristics Disclosure)
`scripts/run_evaluation.py` evaluates 60 sample questions over the 3 internal sample files (`9` chunks) using `DeterministicMockLLM` (`LLM_PROVIDER=mock`) and **custom lexical/token-overlap heuristics** (`app/services/heuristic_eval.py`)—**not** the external `ragas` library and **not** a live OpenAI LLM.

Latest unified MiniLM + TinyBERT + Mock LLM run (`eval_20261212_070758_a2ecf5`):
* Doc/Passage Precision@k: `86.67%` | Hit Recall@k: `88.33%` | MRR: `0.8750`
* Exact Match (factual, mock LLM): `86.27%` | Open-Ended Lexical Heuristic: `56.04%`
* Custom Heuristic Faithfulness: `99.44%` | Insufficient-Context Accuracy: `100.00%` | Avg Total Latency: `86.19 ms`

*(Live OpenAI LLM integration testing is pending API credentials; OpenAI failure/timeout handling without silent fallback is verified via mocked tests.)*

---

## Automated Tests

All **45 passing automated tests** (`pytest -v`, executed on Windows 11 / Python 3.12.14) cover offline unit checks, unified ChromaDB + 384-d MiniLM + TinyBERT integration, ChromaDB migration, BM25 synchronization, mocked OpenAI timeout/failure integrity, and cross-platform path sanitization:
```bash
pytest -v
```
See [`TESTING_AND_EVALUATION_REPORT.md`](TESTING_AND_EVALUATION_REPORT.md) for full categorization across unit tests, integration tests, mocked provider tests, and pending live OpenAI tests.

---

## Known Limitations
1. **Live OpenAI Answer Generation Not Benchmarked:** Offline tests run with `LLM_PROVIDER=mock`; live `openai` calls are implemented with strict error handling/timeouts and tested via mocks pending API key access.
2. **Custom Evaluation Heuristics vs. RAGAS:** End-to-end faithfulness/relevance scores in offline mode use custom token-overlap heuristics rather than the external `ragas` library.
3. **Adversarial Unanswerable Thresholding:** Cross-encoder probability thresholds alone cannot separate topic-matched SQuAD unanswerables from answerables; LLM refusal prompting is required downstream.
4. **Single-Node In-Memory BM25 & Embedded ChromaDB:** Designed for single-host workloads (~1k–5k+ passages); multi-million-passage scaling would require distributed search (e.g., Qdrant/OpenSearch).

---

## License
MIT License — see [`LICENSE`](LICENSE).
