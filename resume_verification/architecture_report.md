# System Architecture & Technical Verification Report

**Project Title:** Production RAG System with Telemetry & Evaluation  
**Auditor:** Senior AI Engineer, RAG Evaluation Specialist & Software Architect  
**Audit Date:** November 22, 2026  
**Repository Path:** `d:\dineth lakshmi\Documents\projects_\rag_system_for_evaluation`  
**Runtime Environment:** Python 3.12.14, win32, ChromaDB SQLite Persistent Storage

---

## 1. System Architecture Overview

The system is a production-engineered Retrieval-Augmented Generation (RAG) platform implementing a multi-stage retrieval architecture designed to eliminate dense retrieval vocabulary mismatch, prevent prompt injection vulnerabilities, and provide deterministic evaluation and telemetry observability.

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion Pipeline"]
        Upload["File Upload (PDF, TXT, MD)"] --> PathCheck["Path Traversal & Size Sanitization<br/>(ingestion.py)"]
        PathCheck --> SHA256["SHA-256 Hash Deduplication<br/>(16-char content hash)"]
        SHA256 --> Extract["Text Extraction<br/>(pypdf / UTF-8 Latin-1)"]
        Extract --> Clean["Text Normalization<br/>(clean_text in chunking.py)"]
        Clean --> Split["Recursive Character Splitter<br/>(Chunk: 800, Overlap: 150)"]
        Split --> Meta["Chunk Metadata Tagging<br/>(id, index, start/end char)"]
    end

    subgraph Storage ["2. Persistent Storage Engine"]
        Meta --> Chroma["ChromaDB HNSW Cosine Index<br/>(data/chroma/chroma.sqlite3)"]
        Meta --> Registry["Document Registry<br/>(documents_registry.json)"]
        Meta --> BM25Build["BM25 Lexical Inverted Index<br/>(BM25Okapi in-memory)"]
    end

    subgraph QueryPipeline ["3. Production Query Path"]
        Query["User Natural Language Query"] --> Route["FastAPI POST /query<br/>(app/api/routes.py)"]
        Route --> Exec["execute_rag_pipeline<br/>(app/services/rag.py)"]
        
        Exec --> DenseSearch["Dense Cosine Search<br/>(VectorStoreManager: top_k*2)"]
        Exec --> BM25Search["BM25 Alphanumeric Search<br/>(BM25Manager: top_k*2)"]
        
        DenseSearch --> RRF["Reciprocal Rank Fusion<br/>RRF(d) = 0.6/(60+r_dense) + 0.4/(60+r_bm25)"]
        BM25Search --> RRF
        
        RRF --> CrossEncoder["Cross-Encoder Neural Reranking<br/>ms-marco-MiniLM-L-6-v2<br/>(Sigmoid Score Calibration)"]
        CrossEncoder --> Filter["Score Threshold Filter<br/>(threshold = 0.20)"]
        
        Filter --> ContextDef["Defensive Prompt Context Boundary<br/>=== UNTRUSTED DOCUMENT CONTEXT ==="]
        ContextDef --> LLM["Answer Synthesis & Citations<br/>(DeterministicMockLLM / ChatOpenAI)"]
        LLM --> AuditLog["Query Audit Logging<br/>(data/telemetry/query_audit.jsonl)"]
        LLM --> Response["Typed QueryResponse JSON"]
    end
```

---

## 2. Technology Stack & Verification Matrix

| Component | Technology / Library | Source Implementation | Status | Audit Verification |
|---|---|---|:---:|---|
| **Language Runtime** | Python 3.12.14 | `.venv/pyvenv.cfg` | **ACTIVE** | Verified working virtualenv |
| **Web Framework** | FastAPI 0.110+, Uvicorn 0.28+ | [`app/main.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/main.py), [`app/api/routes.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/api/routes.py) | **ACTIVE** | 8 typed REST routes exposed |
| **Data Validation** | Pydantic 2.6+, pydantic-settings 2.2+ | [`app/models/schemas.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/models/schemas.py), [`app/config.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/config.py) | **ACTIVE** | Strict schema validation |
| **Vector Database** | ChromaDB 0.4.24 | [`app/services/vector_store.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/vector_store.py) | **ACTIVE** | Persistent SQLite store with 9 chunks |
| **Embeddings** | Deterministic 384-dim Mock / OpenAI | [`app/services/vector_store.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/vector_store.py#L40-L75) | **ACTIVE** | Unit-normalized Murmur3/SHA-256 feature hashing |
| **Lexical Search** | rank-bm25 0.2.2 (BM25Okapi) | [`app/services/hybrid_retrieval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/hybrid_retrieval.py#L21-L83) | **ACTIVE** | Dynamically indexed on ChromaDB text chunks |
| **Rank Fusion** | Reciprocal Rank Fusion (RRF) | [`app/services/hybrid_retrieval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/hybrid_retrieval.py#L102-L159) | **ACTIVE** | Cormack et al. ($k=60, w_d=0.6, w_b=0.4$) |
| **Reranker** | sentence-transformers (CrossEncoder) | [`app/services/reranker.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/reranker.py#L25-L95) | **ACTIVE** | `ms-marco-MiniLM-L-6-v2` with deterministic fallback |
| **Text Parsing** | pypdf 4.1.0 | [`app/services/ingestion.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ingestion.py#L62-L90) | **ACTIVE** | PDF byte streams and UTF-8/Latin-1 text |
| **Chunking Engine** | langchain-text-splitters 0.2.0 | [`app/services/chunking.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/chunking.py#L31-L81) | **ACTIVE** | `RecursiveCharacterTextSplitter` (800 / 150) |
| **Frontend UI** | Streamlit 1.32.0 | [`frontend/streamlit_app.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/frontend/streamlit_app.py) | **ACTIVE** | 5 functional navigation tabs |
| **Telemetry** | Custom Spans, LangSmith, Phoenix | [`app/services/telemetry.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/telemetry.py) | **ACTIVE** | Zero-leak span context & query audit logging |
| **Evaluation** | Deterministic + LLM-as-Judge Scorer | [`app/services/evaluation.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/evaluation.py) | **ACTIVE** | Exact match, RAGAS formulas, refusal checks |

---

## 3. Real Request-to-Response Execution Trace

When a user submits a query (e.g., `POST /query` with `{"question": "What is the P1 incident SLA?", "top_k": 4}`):

1. **API Validation Layer:** `app/api/routes.py::query_documents` validates the Pydantic `QueryRequest` model.
2. **Span Initiation:** `app/services/rag.py::execute_rag_pipeline` starts an audit span `rag.pipeline` via high-resolution monotonic timer `time.perf_counter()`.
3. **Candidate Gathering (Hybrid):**
   - Queries ChromaDB using dense cosine vector similarity over $K \times 2 = 8$ candidates.
   - Queries in-memory BM25 index over the same 8 candidates using alphanumeric tokenization.
4. **Reciprocal Rank Fusion:** Cormack et al. algorithm merges and normalizes scores:
   $$RRF(d) = 0.6 \cdot \frac{1}{60 + rank_{dense}(d)} + 0.4 \cdot \frac{1}{60 + rank_{bm25}(d)}$$
5. **Cross-Encoder Reranking:** Top fused candidates pass into `sentence_transformers.CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`. Raw logits are calibrated using Sigmoid:
   $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
6. **Threshold Filtering:** Chunks with score $< 0.20$ are pruned. If no chunks survive, the system triggers the structured refusal path (`insufficient_context = True`).
7. **Defensive Prompt Construction:** Survived chunks are wrapped in defensive boundaries:
   ```
   === UNTRUSTED DOCUMENT CONTEXT START ===
   Passage [1] (File: incident_response_playbook.txt | Chunk: 0):
   ...
   === UNTRUSTED DOCUMENT CONTEXT END ===
   ```
8. **Generation & Citation Mapping:** LLM extracts answering clauses, attaches structured citations (`SourceCitation`), and checks for evidence containment.
9. **Query Telemetry Logging:** `app/services/telemetry.py::log_query_audit_event` calculates whether each retrieved chunk was actually used in the synthesized answer (`chunk_utilization_rate`) and appends the JSON record to `data/telemetry/query_audit.jsonl`.
10. **Response Serialization:** Emits typed `QueryResponse` with answer, citations, chunks, and timing profile.

---

## 4. Component Implementation Status Classification

- **Fully Implemented:**
  - Document ingestion, text cleaning, recursive chunking.
  - ChromaDB persistent storage, document registry.
  - BM25 Okapi lexical indexing, Dense cosine similarity search.
  - Reciprocal Rank Fusion, Cross-Encoder neural reranking.
  - Defensive prompt boundary wrapping, citation extraction, grounded refusal logic.
  - Query audit logging with chunk utilization rate tracking.
  - Deterministic evaluation service and offline ablation benchmarking suite.
  - Streamlit multi-tab user interface.
- **Partially Implemented / Config-Gated:**
  - **LangSmith Tracing:** Integrated in code (`init_telemetry`), but gated by `LANGCHAIN_TRACING_V2=true` and requires a valid API key (defaults to inactive for zero-cost operation).
  - **Arize Phoenix:** Code contains initialization hook (`ENABLE_PHOENIX=true`), but runs locally with file-based logging by default.
  - **OpenAI Integration:** Fully written in `rag.py` and `vector_store.py`, but defaults to `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock` so the platform runs fully offline without paid API requirements.
- **Mocked / Offline Fallbacks:**
  - `DeterministicMockLLM`: Scans retrieved chunks for ground-truth facts and constructs evidence-grounded answers. This is a deliberate, deterministic design for reproducible evaluation without network latency or external quota exhaustion.
  - `DeterministicMockEmbeddings`: Generates 384-dimensional normalized vectors via Murmur3/SHA256 feature hashing, mimicking `all-MiniLM-L6-v2` dimensionality without PyTorch memory overhead during testing.
