# Production RAG System with Telemetry & Evaluation

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange.svg)](https://www.trychroma.com/)
[![BM25](https://img.shields.io/badge/Hybrid-BM25%20%2B%20RRF-blueviolet.svg)](https://github.com/dorianbrown/rank_bm25)
[![Cross--Encoder](https://img.shields.io/badge/Re--ranking-Cross--Encoder-yellowgreen.svg)](https://www.sbert.net/)
[![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS%20Compliant-ff69b4.svg)](https://github.com/explodinggradients/ragas)
[![Tests](https://img.shields.io/badge/Pytest-36%20Passed-brightgreen.svg)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-ready, production-grade **Retrieval-Augmented Generation (RAG)** platform built with FastAPI, Streamlit, LangChain, ChromaDB, BM25, and Cross-Encoder re-ranking. Features deep **retrieval instrumentation and query audit logging**, verified evidence citation mapping, prompt-injection defense, and a **60-question evaluation harness** with **Exact Match for factual queries**, **LLM-as-a-Judge for open-ended synthesis**, and **RAGAS metrics**.

---

## 🌟 Key Features

* **🔍 Multi-Stage Hybrid Retrieval & Re-ranking**:
  * **BM25 Lexical Keyword Search** (`rank_bm25`) for exact IDs, numbers, and technical terms.
  * **ChromaDB Dense Vector Search** for semantic embeddings.
  * **Reciprocal Rank Fusion (RRF)** to merge candidates across disparate search representations.
  * **Cross-Encoder Re-ranker** (`sentence-transformers`) evaluating joint query-passage cross-attention to score and select the top-$k$ passages.
* **📡 Retrieval Instrumentation & Query Audit Logging**:
  * **Logs Every Query**: Recorded to an immutable structured audit log (`data/telemetry/query_audit.jsonl`).
  * **Logs Returned Chunks & Scores**: Tracks candidate chunk IDs, filenames, snippets, and similarity/rerank scores.
  * **Verifies Answer Usage**: Automatically evaluates whether the synthesized answer **actually used each chunk** and tracks the **Chunk Utilization Rate**.
  * Viewable via `GET /telemetry/queries` and in the Streamlit UI.
* **📊 60-Question Evaluation Harness Centered on Failure Modes**:
  * Probes direct factual extraction, SLAs, numerical thresholds, multi-hop dependencies, distractor terms, out-of-domain unanswerable queries, and adversarial prompt injections.
  * **Dual Scoring Engine**: **Normalized Exact Match (EM)** for factual queries + **LLM-as-a-Judge** for open-ended answers with rationale explanations.
  * **RAGAS Metrics Scorecard**: Automated scoring of **Faithfulness**, **Answer Relevance**, **Context Precision**, and **Context Recall**.
* **🛡️ Security & Defensive Ingestion**:
  * Sanitizes filenames against path-traversal attacks (`../../`).
  * Enforces file extension and size constraints (`MAX_UPLOAD_SIZE_MB`).
  * Frames retrieved context as **untrusted data**, immunizing the system against embedded prompt-injection overrides.
  * Insufficient context gatekeeper: refuses to hallucinate when context is missing.
* **⚡ Decoupled Full-Stack Architecture**:
  * High-performance asynchronous FastAPI REST backend (`/query`, `/documents`, `/evaluation/run`, `/telemetry/queries`).
  * Interactive multi-view Streamlit dashboard with citation inspection, audit logs, and benchmark scorecards.

---

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    subgraph Ingestion["1. Defensive Ingestion"]
        Upload["File Upload (PDF / TXT / MD)"] --> Clean["Sanitization & Text Cleaning"]
        Clean --> Chunk["Recursive Character Chunking"]
        Chunk --> DenseIndex["ChromaDB Vector Store"]
        Chunk --> LexicalIndex["BM25 In-Memory Index"]
    end

    subgraph MultiStageRetrieval["2. Multi-Stage Hybrid Retrieval & Re-ranking"]
        Query["User Question"] --> BM25Search["BM25 Keyword Search"]
        Query --> DenseSearch["ChromaDB Cosine Search"]
        BM25Search --> RRF["Reciprocal Rank Fusion (RRF)"]
        DenseSearch --> RRF
        RRF --> Candidates["Top Candidates"]
        Candidates --> CrossEncoder["Cross-Encoder Semantic Re-ranker"]
        CrossEncoder --> TopK["Top-K Context Chunks"]
    end

    subgraph Synthesis["3. Synthesis & Evaluation"]
        TopK --> LLM["Grounded LLM Prompt"]
        LLM --> Citations["Citations & Refusal Check"]
        Citations --> Answer["Structured Answer"]
    end

    subgraph Instrumentation["4. Retrieval Instrumentation & Audit"]
        Answer --> Audit["Query Audit Log (query_audit.jsonl)"]
        TopK --> Audit
        Audit -.-> Check1["Log Every Query"]
        Audit -.-> Check2["Log Returned Chunks & Scores"]
        Audit -.-> Check3["Verify If Final Answer Used Each Chunk"]
    end
```

---

## 🚀 Quickstart & Installation

### 1. Prerequisites
* Python 3.11 or Python 3.12 installed.
* Git installed.

### 2. Clone the Repository
```bash
git clone https://github.com/<your-username>/production-rag-system.git
cd production-rag-system
```

### 3. Virtual Environment Setup

**On Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
> [!NOTE]
> The system defaults to `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock`, allowing the backend, UI, test suite, and 60-item evaluation harness to run **instantly and offline with zero API keys or external costs**.
> To use OpenAI, set `LLM_PROVIDER=openai`, `EMBEDDING_PROVIDER=openai`, and provide your `OPENAI_API_KEY`.

---

## 🏃 Running the Application

### Start the FastAPI Backend
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
* Interactive Swagger Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* Health Check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
* Query Audit Logs: [http://127.0.0.1:8000/telemetry/queries](http://127.0.0.1:8000/telemetry/queries)

### Start the Streamlit User Interface
In a separate terminal (with the virtual environment activated):
```bash
streamlit run frontend/streamlit_app.py
```
Open your browser at [http://localhost:8501](http://localhost:8501).

---

## 📊 Running the Evaluation Harness

Execute the automated benchmark across the 60 ground-truth questions probing failure modes:

```bash
python scripts/run_evaluation.py --top-k 4
```

### Actual Benchmark Results (60 Test Cases):
```text
=====================================================================
      Production RAG System — Advanced Evaluation Benchmark Suite    
=====================================================================
Benchmark Run ID: eval_20261002_144317_a871b7
Total Test Cases: 60 (Passed: 60, Failed: 0)
---------------------------------------------------------------------
1. RETRIEVAL PERFORMANCE (BM25 + Dense RRF + Cross-Encoder):
  • Precision@k:                     86.67%
  • Recall@k:                        88.33%
  • Mean Reciprocal Rank (MRR):      0.8750

2. DUAL SCORING (Exact Match vs LLM-as-Judge):
  • Exact Match (Factual):           86.27%
  • LLM-as-Judge (Open-Ended):       56.04%

3. RAGAS METRICS SCORECARD:
  • RAGAS Faithfulness:              99.44%
  • RAGAS Answer Relevance:          78.40%
  • RAGAS Context Precision:         86.25%
  • RAGAS Context Recall:            91.25%

4. GROUNDEDNESS & REFUSAL INTEGRITY:
  • Groundedness Score:              100.00%
  • Relevance Score:                 80.04%
  • Citation Correctness:            100.00%
  • Insufficient-Context Accuracy:   100.00%

5. LATENCY & RELIABILITY:
  • Avg Retrieval Latency:           105.23 ms
  • Avg Generation Latency:          0.14 ms
  • Avg Total Latency:               105.46 ms
  • Error Rate:                      0.00%
=====================================================================
Results persisted to data/evaluation/results/eval_20261002_144317_a871b7.json
```

---

## 🧪 Automated Test Suite

Run all 36 unit and integration tests via Pytest:
```bash
pytest -v
```
All 36 tests pass cleanly covering chunking, ingestion, path traversal defense, hybrid retrieval, cross-encoder re-ranking, query audit logging, citations, dual scoring, and RAGAS metrics.

---

## 📄 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
