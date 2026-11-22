# Large-Scale RAG Benchmarking, Real Model Evaluation & Scalability Validation: Baseline Audit & Execution Proposal

**Document Version:** 1.0.0  
**Date:** November 22, 2026  
**Author:** Senior RAG Engineer, ML Researcher, Data Engineer & Independent Evaluation Auditor  
**Workspace:** [`d:/dineth lakshmi/Documents/projects_/rag_system_for_evaluation`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation)  
**Output Directory:** [`large_scale_rag_evaluation/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/)  

---

## 1. Phase 1 — Comprehensive Baseline Project Audit

### 1.1 Existing System Architecture & Data Flow
The current repository implements a modular, clean RAG pipeline following standard enterprise conventions:
- **Ingestion Pipeline ([`app/services/ingestion.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ingestion.py)):** Supports PDF (via `pypdf`), TXT, and Markdown; sanitizes filenames; chunks documents using recursive character splitting (`CHUNK_SIZE=800, CHUNK_OVERLAP=150`); computes SHA-256 deduplication hashes.
- **Lexical Retrieval ([`app/services/hybrid_retrieval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/hybrid_retrieval.py)):** In-memory `BM25Okapi` singleton built from tokenized chunk text.
- **Dense Vector Store ([`app/services/vector_store.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/vector_store.py)):** ChromaDB embedded client persisting to SQLite at `data/chroma/chroma.sqlite3`.
- **Hybrid Fusion ([`app/services/hybrid_retrieval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/hybrid_retrieval.py#L110)):** Reciprocal Rank Fusion (RRF) with constant $k=60$, combining normalized lexical and dense ranks.
- **Cross-Encoder Reranker ([`app/services/reranker.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/reranker.py)):** Lazy-loads `sentence-transformers/ms-marco-TinyBERT-L-2-v2` with logistic sigmoid score transformation $\sigma(s) = \frac{1}{1 + e^{-s}}$.
- **API & UI Layer ([`app/main.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/main.py) & [`frontend/streamlit_app.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/frontend/streamlit_app.py)):** FastAPI REST backend exposing `/health`, `/documents`, `/query`, and `/evaluate/run`; Streamlit interactive multi-tab dashboard.

### 1.2 Baseline Limitations Identified During Audit
1. **Toy Corpus Footprint:** Only 3 sample documents (`acme_platform_architecture.md`, `incident_response_playbook.txt`, `api_security_standards.md`) generating exactly **9 chunks**. Retrieving $K=4$ retrieves $44.4\%$ of the entire database.
2. **Mock Embeddings:** `DeterministicMockEmbeddings` uses SHA-256 bucket hashing mapped to a 128-dimensional normalized vector rather than neural language representations.
3. **Mock LLM:** `DeterministicMockLLM` extracts verbatim sentences from retrieved chunks via regex token matching, mechanically producing artificial 99.44% faithfulness scores.
4. **Weak Refusal Behavior:** On the 12 unanswerable negative controls, `DeterministicMockLLM` achieved only **8.33% refusal accuracy** (1/12) because it greedily extracted sentences based on common word overlap.
5. **Custom RAGAS Proxy:** The official `ragas` library is not installed; metrics are computed via custom token-overlap heuristics in [`app/services/ragas_eval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ragas_eval.py).

### 1.3 Preservation of Legacy Artifacts
All existing benchmark scripts, JSON files, and reports remain strictly preserved and isolated:
- Legacy results: [`RAG_Evaluation_Results/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/)
- Audit artifacts: [`resume_verification/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/resume_verification/) and [`independent_audit_followup/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/independent_audit_followup/)
- New large-scale benchmark: Will be housed exclusively in [`large_scale_rag_evaluation/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/) with independent ChromaDB collections, caching directories, and runner scripts.

---

## 2. Hardware Environment & Capacity Assessment

Empirical system inspection conducted on November 22, 2026:

| Resource Dimension | System Specification | Operational Assessment for Benchmarking |
|---|---|---|
| **Operating System** | Windows 11 AMD64 (10.0.26300) | Fully supported by Python 3.12, PyTorch, ChromaDB |
| **CPU Processing** | 12 Logical Cores (AMD64) | Sufficient for parallel multi-threaded embedding & BM25 indexing |
| **Physical RAM** | 15.35 GB Total (~5.64 GB Available) | Suitable for 1,000-chunk and 10,000-chunk corpora; 100,000 chunks will require batched streaming |
| **Storage Capacity**| 251.61 GB Free on Drive `D:` | Ample space for multi-gigabyte vector indexes, models, and Parquet datasets |
| **GPU Acceleration**| **CUDA Available: False** (Torch CPU 2.14.1) | **CPU-bound execution.** Neural inference must prioritize lightweight models |
| **Cached Models** | `all-MiniLM-L6-v2` & `ms-marco-TinyBERT` | **Already verified and cached locally in HuggingFace cache** |
| **Installed Packages**| `sentence-transformers 6.1.0`, `chromadb 1.5.9`, `datasets 5.0.1` | Ingestion and neural embedding ready out-of-the-box |
| **Missing Packages** | `ragas`, `locust` | Must be installed before Phase 7 (RAGAS) and Phase 9 (Load testing) |

---

## 3. Phase 2 — Real-World Dataset Evaluation & Selection

### 3.1 Comparative Analysis of Candidate Public Datasets

| Candidate Dataset | Corpus Size & Type | Query Characteristics | Relevance Judgment Type | Unanswerable Controls | Licensing | Recommendation |
|---|---|---|---|---|---|:---:|
| **SQuAD v2.0** | ~19,000 real Wikipedia paragraphs; ~500 articles | 130,319 natural questions written by humans | Exact character-span passage grounding | **43,498 built-in negative unanswerable queries** | CC BY-SA 4.0 | **STRONGLY RECOMMENDED** |
| **MS MARCO Passage (Mini / BEIR)** | 8.8M passages (web search queries) | Real Bing queries | Sparse binary passage qrels | No native unanswerable questions (all positive) | Microsoft Non-Commercial | **HIGH (Retrieval Only)** |
| **HotpotQA** | Wikipedia multi-hop abstracts | Complex 2-step reasoning queries | Supporting passage sentences identified | No native unanswerable queries | CC BY-SA 4.0 | Medium (Better for Agentic RAG) |
| **Natural Questions (NQ)** | Wikipedia long/short passages | Real Google search queries | Long/short passage annotations | Has unanswerable queries | Apache 2.0 | High (Large download size ~40 GB) |
| **BEIR: NFCorpus / SciFact** | 3,633 to 5,183 scientific abstracts | Specialized domain queries | Graded relevance judgments (0, 1, 2) | No native unanswerable queries | CC BY-SA / CC BY-NC | Medium (Scale limited to ~5k chunks) |

### 3.2 Recommended Dataset Architecture: Dual-Stream Benchmark
To address both **passage-level information retrieval** and **hallucination/refusal safety**, we propose a **Dual-Stream Benchmark Dataset**:

1. **Primary Retrieval & Generation Corpus (SQuAD v2.0):**
   - **Why It Fits Perfectly:**
     - Real Wikipedia passages covering science, history, geography, and technology.
     - Human-authored questions with exact character-level passage attribution (enables true passage-level Precision@K, Recall@K, and Hit Rate@K, resolving the toy-corpus limitation).
     - Contains **43,498 genuine negative control queries** designed by crowdworkers specifically to look answerable while lacking evidence in the passage. This provides the exact test set required to evaluate refusal accuracy and answerability detection (Phase 8).
     - Standard JSON/Parquet structure accessible via HuggingFace `datasets` (download size is lightweight: ~45 MB).
   - **Corpus Attribution:** SQuAD v2.0 (Rajpurkar et al., Stanford University, CC BY-SA 4.0).
2. **Optional BEIR / MS MARCO Validation Slice:**
   - A standardized 1,000-passage / 100-query slice of MS MARCO to validate that dense embeddings align with classic ad-hoc web search metrics.

---

## 4. Phase 3 & 4 — Model Configuration & Scale Feasibility

### 4.1 Embedding Model: `sentence-transformers/all-MiniLM-L6-v2`
- **Model Parameters:** 22.7M parameters; 384-dimensional dense vectors.
- **Why It Was Chosen:**
  - Already cached locally on this machine (`models--sentence-transformers--all-MiniLM-L6-v2`).
  - Highly optimized for CPU inference with PyTorch (~15–25 ms per query on 12 CPU cores).
  - Top performer in BEIR retrieval benchmarks among models under 100MB.
  - Generates normalized cosine embeddings natively compatible with ChromaDB's HNSW index (`cosine` space).

### 4.2 Cross-Encoder Reranker: `cross-encoder/ms-marco-TinyBERT-L-2-v2`
- **Model Parameters:** 4.4M parameters; 2-layer cross-attention transformer.
- **Why It Was Chosen:**
  - Already cached locally on this machine.
  - Evaluates cross-attention between `(query, passage)` pairs in ~3–4 ms per pair on CPU.
  - Sigmoid-normalized score output provides monotonic candidate re-ranking.

### 4.3 Scale Feasibility Projections (12-Core CPU, 15.35 GB RAM)

```
+----------------------------------------------------------------------------------------------------+
|                               Hardware Scale Feasibility Matrix                                    |
+-------------+----------------+----------------+-----------------+-----------------+----------------+
| Scale Tier  | Indexed Chunks | Eval Queries   | Est. Index Time | Est. Index Size | Feasibility    |
+-------------+----------------+----------------+-----------------+-----------------+----------------+
| **Small**   | 1,000 chunks   | 100 queries    | ~1.5 - 2.5 min  | ~15 MB SQLite   | **IMMEDIATE**  |
|             |                | (80 ans + 20 un)|                 |                 | (Zero Risk)    |
| **Medium**  | 10,000 chunks  | 500 queries    | ~15 - 25 min    | ~140 MB SQLite  | **HIGH**       |
|             |                | (400 ans+100 un)|                 |                 | (Recommended)  |
| **Large**   | 100,000 chunks | 1,000 queries  | ~2.5 - 3.5 hrs  | ~1.4 GB SQLite  | **GATED**      |
|             |                | (800 ans+200 un)|                 |                 | (Post-Approval)|
+-------------+----------------+----------------+-----------------+-----------------+----------------+
```

---

## 5. Phase 5 to 11 — Technical Methodology Plan

### 5.1 Retrieval Strategy Ablation (Phase 5)
Every query will be evaluated across 5 strictly paired configurations:
- **Config A:** BM25 Only (Lexical)
- **Config B:** Dense Retrieval Only (`all-MiniLM-L6-v2`)
- **Config C:** BM25 + Dense (Score Fusion)
- **Config D:** BM25 + Dense + Reciprocal Rank Fusion ($k=60$)
- **Config E:** BM25 + Dense + RRF + Cross-Encoder Reranking (`TinyBERT`)

**Evaluated Metrics:** Precision@1, 2, 4, 5, 10; Recall@5, 10, 20; Hit Rate@5, 10; MRR@10; NDCG@10; MAP@10; Retrieval & Reranking Latency.

### 5.2 Real LLM Generation (Phase 6) & Budget Approval Gate
- **Policy:** As required by the Master Prompt, **zero paid API calls will be made without explicit user approval.**
- **Generation Options:**
  - *Option 1 (Local CPU Inference):* Download a lightweight quantized open-weight instruction model (e.g., `Qwen2.5-1.5B-Instruct` or `HuggingFaceTB/SmolLM2-1.7B-Instruct`) for 100% offline generation on CPU.
  - *Option 2 (Commercial API):* User provides `OPENAI_API_KEY` with an explicit budget cap ($1.00–$2.00) to evaluate `gpt-4o-mini` on a representative sample of 100 queries.
  - *Option 3 (Retrieval-Only First):* Complete the full retrieval benchmark first and mark generation as `PENDING_USER_APPROVAL`.

### 5.3 Official RAGAS Implementation (Phase 7)
- Install `ragas` in `.venv`.
- Build an isolated module: [`large_scale_rag_evaluation/official_ragas_evaluator.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/).
- Compute `Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, and `ContextRecall` using a confirmed judge model.

### 5.4 Statistical Significance Testing (Phase 10)
- Compute paired bootstrap confidence intervals (95% CI, $B=1,000$ iterations) for all $\Delta$ improvements between Dense, Hybrid, and Reranked configurations.
- Execute two-tailed Wilcoxon signed-rank tests across paired query results to confirm whether RRF and Cross-Encoder improvements are statistically significant ($p < 0.05$).

### 5.5 Visualizations (Phase 11)
Generate 10 publication-ready PNG figures in [`large_scale_rag_evaluation/graphs/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/graphs/) using `matplotlib` and `seaborn`.

---

## 6. Proposed Phased Execution Roadmap

1. **Step 1 (Immediate):** User reviews and approves dataset selection (SQuAD v2.0), model configuration (`all-MiniLM-L6-v2` + `TinyBERT`), and execution limits.
2. **Step 2 (Small Scale — 1,000 Chunks / 100 Queries):**
   - Download SQuAD v2.0 dev split (~45 MB).
   - Ingest 1,000 verified passages into an isolated Chroma collection `chroma_benchmark_small`.
   - Build BM25 index on the 1,000 passages.
   - Run the 5-way retrieval ablation across 100 queries (80 answerables, 20 unanswerable negative controls).
   - Generate initial validation metrics, P@K, Recall@K, MRR@10, and latency distributions.
3. **Step 3 (Medium Scale — 10,000 Chunks / 500 Queries):**
   - Scale corpus to 10,000 passages and 500 evaluation queries.
   - Run complete retrieval benchmark and measure scaling curves.
4. **Step 4 (Generation & RAGAS Gate):**
   - Review generation model choice (Local 1.5B CPU vs. OpenAI API) with user approval.
   - Run generation and official RAGAS evaluation on sampled subset.
5. **Step 5 (Large Scale — 100,000 Chunks / 1,000 Queries):**
   - Execute only if medium-scale succeeds and system performance confirms sufficient throughput.
6. **Step 6 (Final Deliverables & Resume Update):**
   - Generate all 14 reports in `large_scale_rag_evaluation/` and update resume bullet points.
