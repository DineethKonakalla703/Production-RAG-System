# System Architecture & Retrieval Workflow

**Project:** Production RAG System with Telemetry & Evaluation  
**Version:** Unified Pipeline (v0.2.0)

---

## 1. Unified Architecture Overview

Both the running FastAPI/Streamlit application (`app/`) and the SQuAD v2.0 evaluation harness (`large_scale_rag_evaluation/`) execute through the **same shared retrieval, embedding, storage, and reranking modules** in `app/services/`:

```mermaid
flowchart TD
    subgraph Client ["Client & API Layer"]
        UI["Streamlit Dashboard (frontend/streamlit_app.py)"]
        API["FastAPI REST API (app/api/routes.py)<br/>/health, /documents/*, /query, /retrieval/compare, /evaluation/*, /benchmarks/squad, /telemetry/queries"]
    end

    subgraph Ingestion ["Ingestion & Chunking"]
        Ingest["Ingestion Service (app/services/ingestion.py)<br/>Cross-Platform Path Sanitization + PDF/TXT/MD Extraction"]
        Chunker["Chunking Service (app/services/chunking.py)<br/>RecursiveCharacterTextSplitter (size=800, overlap=150)"]
    end

    subgraph UnifiedRetrieval ["Unified Retrieval & Reranking Engine (app/services/)"]
        Embed["Embeddings (app/services/embeddings.py)<br/>Default: all-MiniLM-L6-v2 (384-d) | Explicit Mock Option"]
        Chroma["Vector Store (app/services/vector_store.py)<br/>ChromaDB PersistentClient (Cosine HNSW) + Auto Dimension Check"]
        BM25["Lexical Engine (app/services/hybrid_retrieval.py)<br/>Synchronized BM25Manager (auto-invalidates on mutations)"]
        Fusion["Fusion (app/services/hybrid_retrieval.py)<br/>Linear Blend / Reciprocal Rank Fusion (k=60)"]
        Rerank["Reranker (app/services/reranker.py)<br/>Default: cross-encoder/ms-marco-TinyBERT-L-2-v2 (Strict Mode)"]
        RetOrch["Retrieval Orchestrator (app/services/retrieval.py)<br/>retrieve_with_breakdown / compare_retrieval_strategies"]
    end

    subgraph Generation ["Answer Generation & Telemetry"]
        RAG["RAG Pipeline (app/services/rag.py)<br/>Strict OpenAI Integration (Timeouts/No Silent Mock Fallback) + Explicit Mock Mode"]
        Telem["Telemetry (app/services/telemetry.py)<br/>trace_span + query_audit.jsonl"]
        Heur["Custom Eval Heuristics (app/services/heuristic_eval.py)<br/>Lexical Overlap Scorers (Not External RAGAS)"]
    end

    subgraph Benchmarks ["Reproducible SQuAD v2.0 Benchmarks"]
        BenchScripts["index_benchmark.py & run_retrieval_benchmark.py"]
    end

    UI -->|HTTP/JSON| API
    API --> Ingest --> Chunker
    Chunker --> Chroma
    Chroma -->|Mutation Hook| BM25
    Chroma --> Embed

    API --> RAG --> RetOrch
    BenchScripts -->|Shared Imports| RetOrch
    RetOrch --> BM25
    RetOrch --> Chroma
    BM25 --> Fusion
    Chroma --> Fusion
    Fusion --> Rerank
    Rerank --> RAG
    RAG --> Telem
    API --> Heur
```

---

## 2. Configuration & Provider Parity

Configured in [app/config.py](app/config.py) via `Settings`:

| Parameter | Unified Default | Purpose |
|---|---|---|
| `EMBEDDING_PROVIDER` | `"sentence-transformers"` | Default learned dense encoder (`"openai"` and explicit `"mock"` also supported) |
| `EMBEDDING_MODEL` | `"sentence-transformers/all-MiniLM-L6-v2"` | Produces L2-normalized 384-dimensional vectors |
| `EMBEDDING_DIM` | `384` | Enforced against Chroma collection vectors on startup |
| `RERANKER_PROVIDER` | `"cross-encoder"` | Cross-attention reranking (`"heuristic"` and `"none"` opt-in only) |
| `RERANKER_MODEL` | `"cross-encoder/ms-marco-TinyBERT-L-2-v2"` | Joint query-passage logit scoring with sigmoid mapping |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `RETRIEVAL_CANDIDATE_POOL` | `20` | First-stage candidate depth retrieved per branch |
| `STRICT_MODEL_LOADING` | `True` | Prevents silent fallback to weak heuristics when neural models fail |
| `LLM_PROVIDER` | `"mock"` | Extractive offline mode by default; `"openai"` enables real LLM calls with timeouts and strict error propagation |

---

## 3. End-to-End Query Execution Workflow

1. **Request Validation (`app/api/routes.py`):** `POST /query` validates `QueryRequest` (`question` length 2–2000, `top_k`, `score_threshold`).
2. **Stage 1 Retrieval (`app/services/retrieval.py` -> `retrieve_with_breakdown`):**
   - **Lexical branch (`BM25Manager`):** Tokenizes query (`len(w) > 1`), queries the synchronized `BM25Okapi` index over the bound Chroma collection (`top_k=20`).
   - **Dense branch (`VectorStoreManager`):** Encodes query via `all-MiniLM-L6-v2` (384-d) and queries ChromaDB cosine HNSW (`top_k=20`), converting cosine distance $d$ to similarity $1 - d$.
   - **Rank Fusion (`hybrid_search`):** Merges lexical and dense ranks using $RRF(d) = \sum \frac{1}{60 + r_m(d)}$ and min-max normalizes scores to $[0, 1]$.
3. **Stage 2 Neural Reranking (`app/services/reranker.py`):** `CrossEncoderReranker` scores all top fused candidates jointly via `ms-marco-TinyBERT-L-2-v2`, applies sigmoid $\sigma(\text{logit})$, sorts descending, and keeps top `k` (`TOP_K=4`) above `SIMILARITY_SCORE_THRESHOLD=0.2`.
4. **Abstention Gate (`app/services/rag.py`):** If zero chunks pass the threshold, the pipeline short-circuits and returns an insufficient-context refusal without invoking the LLM.
5. **Grounded Synthesis (`app/services/rag.py`):** Formats retrieved passages under untrusted-context delimiters (`=== BEGIN RETRIEVED CONTEXT (UNTRUSTED CONTENT) ===`) and invokes either `ChatOpenAI` (with explicit timeout/retries and no silent fallback on failure) or `DeterministicMockLLM` (only when `LLM_PROVIDER="mock"`).
6. **Telemetry & Audit Logging (`app/services/telemetry.py`):** Records query text, active provider/model metadata, chunk scores, chunk utilization status, and stage latencies to `data/telemetry/query_audit.jsonl`.

---

## 4. ChromaDB Schema Safety & BM25 Synchronization

- **Automatic Dimension Check & Safe Backup (`VectorStoreManager`):** On initialization, `VectorStoreManager` inspects stored vector dimensionality and `embedding_model` metadata. When a mismatch is detected (such as migrating from legacy 128-d mock vectors to 384-d MiniLM), it copies the entire persist directory to a timestamped backup folder, verifies re-embedding into a staging collection, and swaps cleanly only after chunk count parity is verified.
- **Mutation Hook Synchronization (`register_store_mutation_hook`):** Every `add_chunks`, `add_passages_batch`, `delete_document`, or `reset_collection` call notifies any bound `BM25Manager`, marking the BM25 index dirty so the next query automatically rebuilds from ChromaDB.
