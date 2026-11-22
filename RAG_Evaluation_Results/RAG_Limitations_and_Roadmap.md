# Architectural Limitations & Future Engineering Roadmap

**Project:** Production RAG System with Telemetry & Evaluation  
**Author / Engineer:** Dineeth Konakalla (`dineethkonakalla@gmail.com`)  
**Evaluation Date:** November 2026  

---

## 1. Identified Architectural Limitations

While the current architecture provides enterprise-grade hybrid retrieval, strict evaluation metrics, and query audit instrumentation, several technical limitations exist in the v0.1.0 release:

### 1.1 In-Process Vector Store (ChromaDB SQLite File Locking)
- **Current State:** ChromaDB runs as an embedded in-process database backed by SQLite (`chromadb.PersistentClient`).
- **Limitation:** In high-concurrency multi-worker deployments (e.g., Uvicorn running with 4+ workers), concurrent write operations during document ingestion can cause database lock contention (`database is locked` SQLite errors).
- **Impact:** Ingestion is currently restricted to single-process serialization.

### 1.2 Fixed-Size Recursive Character Chunking
- **Current State:** Chunking uses a static 500-character window with 50-character overlap.
- **Limitation:** Fixed-size chunking can fragment complex markdown tables or split multi-paragraph operational procedures across chunk boundaries.
- **Impact:** Multi-hop queries requiring synthesis across adjacent paragraphs rely heavily on higher top-$K$ settings ($K=8$) to capture split context.

### 1.3 In-Memory Lexical Index (BM25)
- **Current State:** The BM25 index is built in-memory over the registered corpus chunks.
- **Limitation:** As corpus size expands from tens of documents to tens of thousands, in-memory BM25 index construction on startup will increase service initialization time and consume server RAM.

### 1.4 Single-Hop Query Processing
- **Current State:** The system executes a single retrieval step per query.
- **Limitation:** The pipeline lacks an iterative agentic loop or Query Decomposition (e.g. Self-RAG or GraphRAG) to break complex multi-step questions into sub-queries.

---

## 2. Engineering Roadmap & Mitigation Strategies

```mermaid
flowchart LR
    subgraph Phase1["Phase 1: Near-Term Enhancements (Q1)"]
        SemanticCache["1. Redis Semantic Cache<br/>(Sub-5ms for repeat queries)"]
        TableParser["2. Table-Aware Chunking<br/>(Markdown/HTML table preservation)"]
    end

    subgraph Phase2["Phase 2: Scale-Out Architecture (Q2)"]
        Qdrant["3. Distributed Vector Engine<br/>(Qdrant / Milvus Cloud)"]
        AsyncIngest["4. Distributed Worker Queue<br/>(Celery + Redis / AWS SQS)"]
    end

    subgraph Phase3["Phase 3: Advanced RAG Strategies (Q3)"]
        HyDE["5. Hypothetical Document Embeddings (HyDE)"]
        AgenticLoop["6. Self-Corrective Agentic RAG<br/>(LangGraph / Adaptive Retrieval)"]
    end

    Phase1 --> Phase2 --> Phase3
```

### 2.1 Near-Term Optimizations (Phase 1)
1. **Semantic Query Caching with Redis:**
   - Deploy a Redis-based vector cache (`redis-py`) to store embedding vectors of incoming queries.
   - If a new query exhibits a cosine similarity $>0.95$ with a cached query, return the cached cited answer immediately in $<5\text{ ms}$, bypassing both vector search and LLM inference.
2. **Structural & Table-Aware Chunking:**
   - Integrate `unstructured` or custom AST parsers to ensure that Markdown tables and code snippets remain intact within a single chunk envelope.

### 2.2 Horizontal Scaling Architecture (Phase 2)
1. **Migrate to Distributed Vector Storage:**
   - Replace embedded ChromaDB with a standalone, distributed vector engine such as **Qdrant** or **Milvus** with HNSW indexing and Scalar Quantization (SQ8/IVF-PQ).
   - Enables horizontal read-replica scaling and eliminates SQLite file-locking constraints.
2. **Asynchronous Ingestion Worker Queue:**
   - Decouple the `POST /documents/upload` endpoint: upload immediately saves file to S3/blob storage and pushes a job to a Celery / Redis queue.
   - Background worker nodes handle PDF text extraction, chunking, and embedding generation asynchronously without blocking FastAPI HTTP threads.

### 2.3 Advanced Retrieval Enhancements (Phase 3)
1. **Hypothetical Document Embeddings (HyDE):**
   - For short or ambiguous queries, have a fast LLM generate a hypothetical passage, embed that passage, and search the vector store. This bridges the semantic gap between questions and dense answers.
2. **Adaptive / Agentic Retrieval Loop:**
   - Implement an iterative retrieval decision engine using LangGraph. If the retrieved chunks fail the confidence threshold, the agent re-formulates the query or triggers a web search fallback.
