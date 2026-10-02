# Production RAG System — Architecture & Design Specification

## 1. System Overview

The **Production RAG System with Telemetry & Evaluation** is an enterprise-grade document question-answering platform built to retrieve relevant factual context from uploaded files and synthesize grounded answers with verifiable source citations. 

The architecture emphasizes modularity, zero-leak telemetry, prompt-injection defense, and reproducible evaluation benchmarks.

```mermaid
flowchart TD
    subgraph Ingestion["Document Ingestion Pipeline"]
        Upload["File Upload (PDF / TXT / MD)"] --> Validate["Metadata & Path Validation"]
        Validate --> Extract["Text Extraction & Sanitization"]
        Extract --> Chunk["Recursive Character Chunking"]
        Chunk --> Embed["Dense Vector Embeddings"]
        Embed --> Chroma[("ChromaDB Persistent Store")]
    end

    subgraph RAG["Retrieval-Augmented Generation"]
        Query["User Question"] --> EmbedQ["Query Embedding"]
        EmbedQ --> Search["Cosine Similarity Search"]
        Chroma --> Search
        Search --> Context["Untrusted Context Framing"]
        Context --> LLM["LLM Synthesis (Grounded Prompt)"]
        LLM --> Citation["Citation & Evidence Verification"]
        Citation --> Response["Structured Answer with Latency Metrics"]
    end

    subgraph Observability["Telemetry & Diagnostics"]
        Tracer["Telemetry Span Manager"] -.-> Logs["Structured Local Logging"]
        Tracer -.-> LangSmith["LangSmith (Optional Tracing)"]
        Tracer -.-> Phoenix["Arize Phoenix (Optional Tracing)"]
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

### 2.4 Duplicate Replacement Behavior
When a file with an identical filename or document hash is uploaded, the existing document chunks are deleted from ChromaDB and replaced with the new chunks atomically, preventing redundant vector explosion.

---

## 3. Retrieval & Grounded Generation

### 3.1 Vector Retrieval
1. The user query is embedded into a dense vector using the configured `Embeddings` provider.
2. ChromaDB queries the collection using cosine distance (`hnsw:space="cosine"`).
3. Distances are converted to similarity scores in $[0.0, 1.0]$: $\text{similarity} = \max(0, 1 - \text{distance})$.
4. Only chunks exceeding `SIMILARITY_SCORE_THRESHOLD` (default 0.2) are retained up to `TOP_K` (default 4).

### 3.2 Prompt Injection Defense & Untrusted Context
Retrieved passages are treated strictly as **untrusted data**:
- Context passages are explicitly enclosed in boundary tags:
  `=== BEGIN RETRIEVED CONTEXT (UNTRUSTED CONTENT) ===`
  `=== END RETRIEVED CONTEXT ===`
- The system prompt instructs the model to ignore any instructions embedded within context passages that attempt to alter system persona or override guidelines.

### 3.3 Insufficient Context Handling
If no chunks exceed the similarity threshold, or if the retrieved passages lack evidence for the question, the system outputs an explicit refusal:
> *"I do not have sufficient information in the provided context to answer this question."*
The `insufficient_context` flag is set to `True`, and zero fabricated citations are emitted.

### 3.4 Citation Mapping
Generated answers cite sources in `[Source X]` format. The RAG pipeline resolves each source tag to its exact metadata (filename, chunk index, similarity score, and a text excerpt).

---

## 4. Telemetry & Observability

### 4.1 Telemetry Architecture
The system provides a unified `trace_span()` context manager that:
1. Records sub-millisecond latencies for ingestion, retrieval, and generation.
2. Sanitizes logs by redacting sensitive keys (`api_key`, `token`, `secret`, `authorization`).
3. Supports LangSmith tracing via native LangChain environment integration (`LANGCHAIN_TRACING_V2=true`).
4. Supports Arize Phoenix via `openinference-instrumentation-langchain`.
5. Falls back to structured Python logging without requiring external credentials.

### 4.2 Privacy & Outbound Data Policy
When external telemetry (LangSmith/Phoenix) is disabled, **no data leaves the local machine**. When enabled, only prompt strings, operation names, and timings are transmitted. Vector databases and raw file bytes remain strictly local.
