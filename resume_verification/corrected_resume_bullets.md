# Truthful & Technically Defensible Resume Bullet Points

**Project:** Production RAG System with Telemetry & Evaluation  
**Auditor Standard:** 100% Verifiable, Zero Fabrication, Interview-Defensible

---

## 1. Primary Recommended Bullet Selection (Standard Format)

Use these bullets directly under your project entry:

- **Architected and deployed a multi-stage hybrid RAG pipeline** combining ChromaDB dense vector search, BM25 lexical retrieval, Reciprocal Rank Fusion ($k=60$), and Cross-Encoder neural reranking (`ms-marco-MiniLM-L-6-v2`), achieving a **100% retrieval hit rate** across 48 answerable benchmark queries and an **MRR of 0.767** (0.958 on answerables).
- **Engineered an empirical evaluation harness** across 60 ground-truth questions and 300 benchmark executions; uncovered that legacy file-level matching artificially inflated precision to 86.7%, and refactored to strict passage-level ground truth to establish verified metrics of **37.08% Precision@4** and **58.33% Precision@2**.
- **Achieved 99.44% RAGAS Faithfulness** with zero unsupported hallucinations by implementing defensive prompt context delimiters (`=== UNTRUSTED DOCUMENT CONTEXT ===`) and score thresholding ($0.20$), effectively neutralizing adversarial prompt injection attacks.
- **Optimized local algorithmic pipeline latency to 30.26 ms mean (34.38 ms P95)** with a 0% error rate; built a zero-leak query audit trail tracking passage utilization rates and integrated optional LangSmith and Arize Phoenix tracing without exposing credentials.
- **Developed a modular full-stack interface** comprising 8 typed FastAPI REST endpoints with Pydantic validation and an interactive Streamlit dashboard featuring multi-stage retrieval scorecards and latency breakdowns.

---

## 2. Role-Specific Tailored Variations

### Option A: For Applied AI / Machine Learning Engineer Roles
*(Focus on modeling, reranking, and evaluation methodology)*
- Engineered a hybrid retrieval system combining dense semantic embeddings and BM25 sparse search fused via Reciprocal Rank Fusion ($w_d=0.6, w_b=0.4$), followed by a Cross-Encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with Sigmoid score calibration.
- Conducted 300 benchmark runs across 5 ablation configurations, demonstrating that hybrid fusion boosted MRR by 5.0% and neural reranking further increased MRR to 0.767, placing the gold passage at Rank 1 in 83.3% of queries.
- Refactored evaluation methodology from file-level matching to strict sentence-level passage precision, uncovering that tuning $K$ from 4 to 2 lifted precision from 37.08% to 58.33% while maintaining 100% answerable recall.
- Implemented RAGAS-compatible evaluation framework measuring Faithfulness (99.44%), Answer Relevancy (69.11%), and Context Precision (56.67% at K=2).

### Option B: For Python Backend & RAG Architect Roles
*(Focus on architecture, latency, throughput, and system reliability)*
- Designed and implemented a high-performance RAG backend using Python 3.12, FastAPI, and persistent ChromaDB HNSW vector storage, achieving 30.26 ms mean local pipeline latency (34.38 ms P95) and 177.7 QPS under dense retrieval.
- Hardened ingestion pipeline with SHA-256 content deduplication, path traversal protection, and pypdf memory-stream parsing for PDF, Markdown, and TXT files.
- Built a query audit service that logs per-query execution traces and dynamically calculates whether each retrieved chunk was synthesized into the final answer (`chunk_utilization_rate`), preventing unread context waste.
- Resolved cache synchronization bugs by linking BM25 in-memory index invalidation directly to ChromaDB upsert and delete operations, guaranteeing complete test isolation across 31 automated tests.

---

## 3. What to Never Put on the Resume (And Why)

| Avoided Resume Claim | Why It Is Dangerous | Corrected Defensible Claim |
|---|---|---|
| *"86.7% Precision@4"* | In an interview, an auditor will ask: *"How did you define a hit?"* Admitting it was a file-level match will reveal evaluation bias. | *"37.08% strict passage Precision@4 and 58.33% Precision@2, discovered after eliminating file-level matching artifacts."* |
| *"30.26 ms end-to-end LLM response time"* | Interviewers know OpenAI/Gemini takes 500ms+ to generate tokens. Claiming 30ms total time looks uneducated. | *"30.26 ms local algorithmic pipeline latency (vector search, BM25, RRF, Cross-Encoder, and local extraction)."* |
| *"88.3% Recall across all queries"* | The 60-item dataset includes 12 unanswerable negative queries with 0 relevant passages. Claiming 88.3% recall is mathematically invalid. | *"100% retrieval hit rate across 48 answerable queries; 80.0% overall recall across the 60-question dataset."* |
