# Production RAG System with Telemetry & Evaluation

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange.svg)](https://www.trychroma.com/)
[![Tests](https://img.shields.io/badge/Pytest-30%20Passed-brightgreen.svg)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-ready, modular **Retrieval-Augmented Generation (RAG)** application built with FastAPI, Streamlit, LangChain, and ChromaDB. Featuring verified evidence citation mapping, prompt-injection defense, deterministic evaluation metrics (Precision@k, Recall@k, MRR, Groundedness), and non-invasive telemetry tracing with LangSmith and Arize Phoenix.

---

## 🌟 Key Features

* **🛡️ Defensive Document Ingestion**: Supports PDF, TXT, and Markdown with file type and size constraints, path traversal sanitization, and deterministic SHA-256 duplicate deduplication.
* **🔍 Verified Grounded Q&A**: Answers strictly from retrieved evidence with source citations and similarity scores. Rejects out-of-domain queries with explicit insufficient-evidence refusals rather than hallucinations.
* **🧱 Prompt Injection Defense**: Treats retrieved context passages as untrusted data, isolating system instructions and neutralizing adversarial overrides.
* **📊 Deterministic Evaluation Framework**: Measures retrieval quality (Precision@k, Recall@k, MRR) and generation quality (Groundedness, Relevance, Citation Correctness) against ground-truth benchmarks. Persists run histories for regression tracking.
* **📡 Zero-Leak Telemetry & Observability**: Optional integrations for **LangSmith** and **Arize Phoenix**, coupled with structured sub-millisecond local logging that automatically redacts API keys and secrets.
* **⚡ Decoupled Full-Stack Architecture**: High-performance asynchronous FastAPI backend paired with an interactive multi-view Streamlit dashboard.

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    subgraph ClientLayer["Client & User Interfaces"]
        UI["Streamlit Frontend (:8501)"]
        API_Client["REST API Clients / Swagger (:8000)"]
    end

    subgraph Backend["FastAPI Backend Application"]
        Router["API Router (/query, /documents, /eval)"]
        IngestService["Ingestion & Chunking Service"]
        RAGService["RAG Orchestrator & Citation Mapper"]
        EvalService["Evaluation Benchmark Runner"]
        TelemetryService["Telemetry & Logging Manager"]
    end

    subgraph Storage["Persistence Layer"]
        Chroma[("ChromaDB Vector Store")]
        DiskUploads[("Sanitized File Storage")]
        EvalResults[("Local Evaluation Run JSONs")]
    end

    UI --> Router
    API_Client --> Router
    Router --> IngestService
    Router --> RAGService
    Router --> EvalService
    IngestService --> DiskUploads
    IngestService --> Chroma
    RAGService --> Chroma
    EvalService --> RAGService
    EvalService --> EvalResults
    TelemetryService -.-> Router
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

### 3. Create and Activate Virtual Environment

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

### 5. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
> [!NOTE]
> The system defaults to `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock`, enabling you to immediately run the backend, UI, tests, and evaluation benchmarks **completely offline without requiring an API key or downloading large models**.
> To use OpenAI, simply set `LLM_PROVIDER=openai`, `EMBEDDING_PROVIDER=openai`, and provide your `OPENAI_API_KEY`.

---

## 🏃 Running the Application

### Start the FastAPI Backend
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
* Interactive API Documentation (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* Alternative API Documentation (ReDoc): [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
* Health Check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### Start the Streamlit User Interface
In a separate terminal (with the virtual environment activated):
```bash
streamlit run frontend/streamlit_app.py
```
Open your browser at [http://localhost:8501](http://localhost:8501).

---

## 🧪 Testing & Reliability

The test suite contains 30 comprehensive unit and integration tests covering configuration validation, chunking, sanitization, path-traversal prevention, vector search, prompt-injection resilience, citations, evaluation metrics, and API endpoints.

Run all tests via pytest:
```bash
pytest -v
```

---

## 📊 Running the Evaluation Benchmark

Execute the reproducible evaluation benchmark across the ground-truth dataset (`data/evaluation/dataset.json`):

```bash
python scripts/run_evaluation.py --top-k 4
```

### Sample Output:
```text
=====================================================================
      Production RAG System — Evaluation Benchmark Suite            
=====================================================================
[INFO] Vector store is empty. Ingesting baseline evaluation documents...
  Indexed: acme_platform_architecture.md (3 chunks)
  Indexed: incident_response_playbook.txt (2 chunks)

[INFO] Running evaluation with top_k=4...

---------------------------------------------------------------------
Benchmark Run ID: eval_20261002_140838_dd1a45
Total Test Cases: 8 (Passed: 8, Failed: 0)
---------------------------------------------------------------------
RETRIEVAL PERFORMANCE:
  • Precision@k:                     70.83%
  • Recall@k:                        75.00%
  • Mean Reciprocal Rank (MRR):      0.7500

ANSWER QUALITY & FAITHFULNESS:
  • Groundedness Score:              100.00%
  • Relevance Score:                 61.58%
  • Citation Correctness:            100.00%
  • Insufficient-Context Accuracy:   100.00%

LATENCY & RELIABILITY:
  • Avg Retrieval Latency:           4.11 ms
  • Avg Generation Latency:          0.28 ms
  • Avg Total Latency:               4.42 ms
  • Error Rate:                      0.00%
=====================================================================
[SUCCESS] Results persisted to data/evaluation/results/eval_20261002_140838_dd1a45.json
```

---

## 📡 Telemetry & Observability Configuration

### LangSmith (Optional)
To stream trace spans to LangSmith:
1. In `.env`, set:
   ```env
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=your-langsmith-api-key
   LANGCHAIN_PROJECT=production-rag-system
   ```
2. Restart the backend. LangChain will automatically emit spans for all model and retrieval chains.

### Arize Phoenix (Optional)
To enable Phoenix local telemetry:
1. Install Phoenix extras:
   ```bash
   pip install arize-phoenix openinference-instrumentation-langchain
   ```
2. In `.env`, set:
   ```env
   ENABLE_PHOENIX=true
   ```
3. Restart the backend. Phoenix UI will be available at [http://localhost:6006](http://localhost:6006).

---

## 📁 Repository Structure

```text
production-rag-system/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI entry point & lifespan
│   ├── config.py                # Pydantic Settings & environment validation
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py            # REST API endpoints (/query, /documents, /eval)
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py           # Pydantic request & response schemas
│   └── services/
│       ├── __init__.py
│       ├── chunking.py          # Text sanitization and recursive chunking
│       ├── embeddings.py        # Configurable Embeddings (Mock, OpenAI)
│       ├── vector_store.py      # ChromaDB persistent manager & catalog
│       ├── ingestion.py         # File validation & document parser
│       ├── retrieval.py         # Vector similarity search & thresholding
│       ├── rag.py               # RAG prompt orchestration & citations
│       ├── evaluation.py        # Benchmark metrics computation & persistence
│       └── telemetry.py         # Observability spans & credential redaction
├── frontend/
│   └── streamlit_app.py         # Multi-view Streamlit UI
├── tests/
│   ├── test_config.py           # Settings and security validation tests
│   ├── test_chunking.py         # Chunking and cleaning tests
│   ├── test_ingestion.py        # Ingestion, extraction, and path tests
│   ├── test_retrieval.py        # Chroma search & threshold tests
│   ├── test_rag.py              # Pipeline, citations, injection defense
│   ├── test_evaluation.py       # Metrics calculations and evaluation run
│   └── test_api.py              # FastAPI endpoints TestClient tests
├── data/
│   ├── uploads/                 # Local directory for uploaded files (.gitignore)
│   ├── chroma/                  # ChromaDB persistent storage (.gitignore)
│   ├── sample_documents/        # Public test documents for evaluation
│   └── evaluation/
│       ├── dataset.json         # Benchmark questions & ground-truth answers
│       └── results/             # Persisted evaluation run JSONs (.gitignore)
├── docs/
│   ├── architecture.md          # In-depth architectural & security design
│   └── evaluation.md            # Benchmark methodology and metric formulas
├── scripts/
│   └── run_evaluation.py        # Terminal evaluation runner
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

---

## 🔒 Security & Production Hardening

* **Path Traversal Defense**: All filenames pass through strict basename sanitization.
* **Credential Hygiene**: API keys are loaded via environment variables and never logged or serialized.
* **Untrusted Context Separation**: Document context is framed strictly as untrusted data to defend against prompt injection.
* **Safe Error Handling**: Internal exception stack traces are masked from client responses with generic error details.
* **Resource Limits**: Enforces request payload size bounds and top-k retrieval constraints.

---

## 📄 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
