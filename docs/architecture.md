# Production RAG System — Architecture & Design Specification

## 1. System Overview

The **Production RAG System with Telemetry & Evaluation** is an enterprise-grade document question-answering platform built to retrieve relevant factual context from uploaded files and synthesize grounded answers with verifiable source citations. 

The architecture features a multi-stage retrieval pipeline (**BM25 + Dense RRF + Cross-Encoder Re-ranking**), comprehensive retrieval instrumentation and query audit logging, zero-leak telemetry, prompt-injection defense, and a 60-question dual-scoring evaluation harness featuring exact match, LLM-as-a-judge, and RAGAS metrics.

```mermaid
flowchart TD
    subgraph Ingestion["1. Defensive Ingestion Pipeline"]
        Upload["File Upload (PDF / TXT / MD)"] --> Validate["Metadata & Path Traversal Sanitization"]
        Validate --> Extract["Text Extraction & Cleaning"]
        Extract --> Chunk["Recursive Character Chunking"]
        Chunk --> DenseIndex["ChromaDB Vector Store"]
        Chunk --> LexicalIndex["BM25 In-Memory Index"]
    end

    subgraph MultiStageRetrieval["2. Multi-Stage Hybrid Retrieval & Re-ranking"]
        Query["User Question"] --> BM25Search["BM25 Lexical Keyword Search"]
        Query --> DenseSearch["ChromaDB Cosine Similarity Search"]
        BM25Search --> RRF["Reciprocal Rank Fusion (RRF)"]
        DenseSearch --> RRF
        RRF --> Candidates["Top-N Candidates (RRF Scored)"]
        Candidates --> CrossEncoder["Cross-Encoder Semantic Re-ranker"]
        CrossEncoder --> TopK["Top-K Re-ranked Context Chunks"]
    end

    subgraph Generation["3. Grounded Synthesis & Citation Mapping"]
        TopK --> ContextFrame["Untrusted Context Framing"]
        ContextFrame --> LLM["LLM Synthesis (Grounded System Prompt)"]
        LLM --> Citations["Citation Resolution & Refusal Gate"]
        Citations --> Answer["Answer + Citations + Latency Profile"]
    end

    subgraph Instrumentation["4. Retrieval Instrumentation & Telemetry"]
        Answer --> AuditLog["Query Audit Logger (query_audit.jsonl)"]
        TopK --> AuditLog
        AuditLog -.-> TrackQuery["Log Every Query"]
        AuditLog -.-> TrackChunks["Log Returned Chunks & Scores"]
        AuditLog -.-> TrackUtilization["Check If Final Answer Used Each Chunk"]
        AuditLog -.-> LangSmith["LangSmith (Optional Tracing)"]
        AuditLog -.-> Phoenix["Arize Phoenix (Optional Tracing)"]
    end
```

---

## 2. Ingestion Pipeline

### 2.1 File Validation & Security
Uploaded files are subjected to defensive security boundaries before processing:
- **Allowed Formats**: `.pdf`, `.txt`, `.md`, `.markdown`. Executable or unapproved MIME types are rejected immediately with HTTP 400.
- **Path Traversal Protection**: Filenames are sanitized via `sanitize_filename()` using `Path.name` extraction and alphanumeric sanitization. Relative directory traversals (`../../`) are stripped.
- **Upload Size Bounds**: Strict size limits (configurable via `MAX_UPLOAD_SIZE_MB`, default 25MB) prevent memory exhaustion and denial-of-service.
- **Document Hashing**: A deterministic SHA-256 fingerprint (`document_id`) is calculated from file bytes to detect duplicate content.

### 2.2 Extraction & Cleaning
- **PDF Extraction**: Processed via `pypdf.PdfReader` with stream-based page iteration.
- **Text / Markdown**: UTF-8 stream decoding with Latin-1 fallbacks for legacy encoding.
- **Sanitization**: Null bytes (`\x00`), non-printable control characters, and redundant whitespace are cleaned while preserving paragraph boundaries.

### 2.3 Chunking Strategy
- Uses LangChain's `RecursiveCharacterTextSplitter` with configurable `CHUNK_SIZE` (default 800 chars) and `CHUNK_OVERLAP` (default 150 chars).
- Preserves sentence breaks (`\n\n`, `\n`, `. `, `? `, `! `).
- Metadata attached to each chunk:
  - `chunk_id`: Unique identifier (`{doc_id}_chunk_{index}`)
  - `document_id`: Parent document SHA-256 hash
  - `filename`: Human-readable source name
  - `chunk_index`: 0-indexed position
  - `total_chunks`: Total chunks for the document
  - `start_char` / `end_char`: Approximate character offsets in parent document

---

## 3. Multi-Stage Retrieval & Re-ranking

### 3.1 Stage 1: Hybrid Retrieval (BM25 + Dense RRF)
To ensure both exact keyword matching (for error codes, version strings, numbers, and technical terms) and semantic generalization, the system employs hybrid search:
1. **BM25 Lexical Search**: Powered by `rank_bm25.BM25Okapi` over tokenized document chunks.
2. **Dense Semantic Search**: Powered by ChromaDB using cosine distance embedding indexing.
3. **Reciprocal Rank Fusion (RRF)**:
   $$\text{RRF Score}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{BM25}}(d)}$$
   Candidates from both retrievers are merged and ranked without requiring score calibration across disparate vector spaces.

### 3.2 Stage 2: Cross-Encoder Re-ranking
Top candidates from the hybrid stage are evaluated by a **Cross-Encoder Re-ranker**:
- Cross-encoders perform joint cross-attention over `(query, passage)` pairs, capturing token-level interactions, keyword proximity, and phrase alignments far more accurately than bi-encoder embeddings alone.
- Powered by `sentence-transformers` cross-encoder models with an intelligent built-in semantic interaction model.
- Top-$k$ chunks passing the similarity threshold are passed to context synthesis.

---

## 4. Grounded Synthesis & Security

### 4.1 Prompt Injection Defense & Untrusted Context
Retrieved passages are treated strictly as **untrusted data**:
- Context passages are explicitly enclosed in boundary tags:
  `=== BEGIN RETRIEVED CONTEXT (UNTRUSTED CONTENT) ===`
  `=== END RETRIEVED CONTEXT ===`
- The system prompt instructs the model to ignore any instructions embedded within context passages that attempt to alter system persona or override guidelines.

### 4.2 Insufficient Context Gatekeeper
If no chunks exceed the similarity threshold, or if the retrieved passages lack evidence for the question, the system outputs an explicit refusal:
> *"I do not have sufficient information in the provided context to answer this question."*
The `insufficient_context` flag is set to `True`, and zero fabricated citations are emitted.

### 4.3 Citation Mapping
Generated answers cite sources in `[Source X]` format. The RAG pipeline resolves each source tag to its exact metadata (filename, chunk index, similarity score, and a text excerpt).

---

## 5. Retrieval Instrumentation & Audit Logging

The platform instruments the retrieval lifecycle to monitor search quality and chunk utilization:
1. **Log Every Query**: Every incoming user question is recorded with a unique `query_id` and timestamp.
2. **Log Returned Chunks**: Full audit record of every chunk returned, including chunk ID, source file, chunk index, and snippet.
3. **Track Similarity Scores**: Records dense, BM25, and cross-encoder re-rank scores.
4. **Chunk Utilization Verification**: Automatically assesses whether the final generated answer **actually used each chunk** (via citation reference and factual sentence overlap) and computes the **Chunk Utilization Rate** (`used_chunks / total_retrieved`).
5. **Audit Storage**: Appends structured JSON lines to `data/telemetry/query_audit.jsonl`, queryable via `GET /telemetry/queries` and visualized in the Streamlit UI.
