# Production RAG System — Architecture & Design Specification

## 1. System Overview

The **Production RAG System with Telemetry & Evaluation** is a Retrieval-Augmented Generation platform engineered so that both the live FastAPI/Streamlit application and the reproducible SQuAD v2.0 retrieval benchmarks execute through the **exact same unified retrieval, embedding, storage, and reranking services** (`app/services/`).

```mermaid
flowchart TD
    subgraph Ingestion["1. Cross-Platform Defensive Ingestion"]
        Upload["File Upload (PDF / TXT / MD)"] --> Validate["Cross-Platform Path & Size Sanitization"]
        Validate --> Extract["Text Extraction & Cleaning"]
        Extract --> Chunk["Recursive Character Chunking (800 / 150)"]
        Chunk --> DenseIndex["ChromaDB Vector Store (384-d MiniLM)"]
        Chunk --> Hook["Mutation Hook"]
        Hook --> LexicalIndex["Synchronized BM25 Index"]
    end

    subgraph MultiStageRetrieval["2. Unified Multi-Stage Retrieval & Re-ranking"]
        Query["User Question"] --> BM25Search["BM25 Lexical Search (rank_bm25)"]
        Query --> DenseSearch["ChromaDB Cosine Search (all-MiniLM-L6-v2)"]
        BM25Search --> RRF["Reciprocal Rank Fusion (RRF, k=60)"]
        DenseSearch --> RRF
        RRF --> Candidates["Top-20 Candidate Pool"]
        Candidates --> CrossEncoder["TinyBERT Cross-Encoder (Strict Mode)"]
        CrossEncoder --> TopK["Top-K Context Chunks"]
    end

    subgraph Generation["3. Grounded Synthesis & Strict Provider Integrity"]
        TopK --> ContextFrame["Untrusted Context Framing"]
        ContextFrame --> LLM["LLM Engine (OpenAI w/ Timeout & No Silent Fallback, or Explicit Mock)"]
        LLM --> Citations["Citation Resolution & Refusal Gate"]
        Citations --> Answer["Answer + Citations + Provider & Latency Metadata"]
    end

    subgraph Instrumentation["4. Telemetry & Evaluation"]
        Answer --> AuditLog["Query Audit Log (query_audit.jsonl)"]
        TopK --> AuditLog
        AuditLog -.-> LangSmith["LangSmith (Optional)"]
        AuditLog -.-> Phoenix["Arize Phoenix (Optional)"]
    end
```

---

## 2. Ingestion & Cross-Platform Safety

- **Supported Formats**: `.pdf`, `.txt`, `.md`, `.markdown` (max size controlled by `MAX_UPLOAD_SIZE_MB=25`).
- **Cross-Platform Path Traversal Defense**: `sanitize_filename()` in `app/services/ingestion.py` normalizes both `/` and `\` path separators before extracting the final basename and stripping unsafe characters, ensuring identical traversal sanitization across Windows and Linux.
- **Chunking Strategy**: `RecursiveCharacterTextSplitter` with `CHUNK_SIZE=800` and `CHUNK_OVERLAP=150`, tracking `chunk_id`, `document_id`, `filename`, `chunk_index`, `total_chunks`, `start_char`, and `end_char`.

---

## 3. Unified Retrieval & Reranking Pipeline

1. **Learned Dense Embeddings (`app/services/embeddings.py`)**: Uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalized) by default (`EMBEDDING_PROVIDER="sentence-transformers"`). Deterministic hash vectors (`DeterministicMockEmbeddings`) remain available strictly as an opt-in offline test option (`EMBEDDING_PROVIDER="mock"`).
2. **Vector Store & Safe Migration (`app/services/vector_store.py`)**: `VectorStoreManager` manages ChromaDB cosine HNSW collections, validates embedding dimensionality on startup, backs up legacy mismatched collections prior to rebuilding, and notifies registered BM25 mutation hooks on add/delete/reset.
3. **Synchronized BM25 & Hybrid RRF (`app/services/hybrid_retrieval.py`)**: `BM25Manager` refreshes automatically via mutation hooks and computes Okapi BM25 scores (`len(w) > 1` tokenization) fused with dense cosine scores via Linear Fusion or Reciprocal Rank Fusion ($k=60$).
4. **Cross-Encoder Re-ranking (`app/services/reranker.py`)**: `CrossEncoderReranker` loads `cross-encoder/ms-marco-TinyBERT-L-2-v2` strictly (`STRICT_MODEL_LOADING=True`) and scores candidate pairs jointly via sigmoid-normalized logits. Silent downgrade to lexical heuristics is disabled by default.

---

## 4. Synthesis, Strict Error Handling & Telemetry

- **Prompt Injection Defense**: Retrieved passages are enclosed in `=== BEGIN RETRIEVED CONTEXT (UNTRUSTED CONTENT) ===` tags with system instructions treating context strictly as untrusted data.
- **Insufficient Context Gatekeeper**: When zero chunks meet `SIMILARITY_SCORE_THRESHOLD` (0.2), the pipeline returns an abstention message without invoking the LLM.
- **LLM Provider Integrity**: OpenAI calls configure explicit timeouts (`LLM_REQUEST_TIMEOUT_S=30.0`) and retries (`LLM_MAX_RETRIES=2`), mapping timeouts/rate-limits/auth errors to HTTP 504/503/502 via `LLMProviderError` without ever silently substituting mock responses.
- **Query Audit Telemetry**: `data/telemetry/query_audit.jsonl` logs active model providers, returned chunks, scores, latency breakdowns, and chunk utilization rates.
