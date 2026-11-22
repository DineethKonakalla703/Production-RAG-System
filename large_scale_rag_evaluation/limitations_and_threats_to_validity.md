# Limitations & Threats to Validity: Small-Scale RAG Benchmark

**Document Purpose:** Independent scientific assessment of methodological boundaries, statistical limitations, and threats to validity for the 1,000-chunk SQuAD v2 evaluation.  
**Auditor:** Senior RAG Engineer & Independent Evaluation Auditor  
**Date:** November 22, 2026  

---

## 1. Threats to Internal Validity

### 1.1 Incomplete Relevance Judgments (The Unannotated Passage Problem)
- **The Issue:** SQuAD annotations designate exactly one primary paragraph as the ground-truth context for each question. However, in an indexed corpus of 1,000 Wikipedia passages, related articles or adjacent sections often mention the exact same historical date, entity, or numerical value.
- **Observed Impact:** When evaluating under **Primary SQuAD Passage Ground Truth**, MRR@10 for the reranked pipeline is **0.9135**. When evaluating under **Answer-Bearing Passage Ground Truth** (any passage containing the verified answer string), MRR@10 rises to **0.9260**.
- **Mitigation in this Study:** We explicitly report both metrics side-by-side in [`benchmark_comparison.md`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/benchmark_comparison.md) and demonstrate in Figure 8 that incomplete annotations create a conservative lower-bound bias on true retrieval quality.

### 1.2 Lexical Alignment & Crowdworker Authoring Bias
- **The Issue:** SQuAD queries were authored by human crowdworkers who were presented with the paragraph while formulating questions. This authoring process inherently encourages question formulations that reuse distinctive vocabulary, named entities, and phrasing from the text.
- **Observed Impact:** This explains why BM25 alone performed exceptionally well (MRR: 0.8496, P@1: 78.75%). In open-domain production environments where end-users ask ill-defined, colloquial, or conceptual questions, BM25 performance typically degrades significantly relative to dense semantic embeddings.

---

## 2. Threats to Construct Validity

### 2.1 The Limits of Similarity Thresholding for Refusal (Phase 8 Finding)
- **The Finding:** A central discovery of this benchmark is that **retrieval score thresholding alone is insufficient to identify unanswerable queries**:
  - Dense Top-1 Similarity: **0.5965 (Answerables) vs. 0.5720 (Unanswerables)**.
  - Cross-Encoder Top-1 Probability: **0.7335 (Answerables) vs. 0.6622 (Unanswerables)**.
- **Why Naive Thresholding Fails:** SQuAD v2 unanswerable questions were adversarially designed to be *about* the same topic as the passage (e.g., asking about a Norman church destruction when the text describes Norman church construction). As a result, the retriever retrieves the topic-relevant passage with high lexical and semantic similarity scores.
- **Construct Implication:** Information retrieval systems measure *relevance*, not *truth value* or *logical entailment*. Refusal detection must be handled by an downstream reader/NLI module (Natural Language Inference) or an explicit LLM self-verification step, rather than arbitrary score cutoffs in the vector database.

### 2.2 Extractive vs. Generative Metric Boundaries
- The current benchmark evaluates information retrieval (retrieving the correct text chunks).
- Because generative LLM execution was omitted in accordance with the user's execution rules (zero paid API calls without approval), this benchmark directly measures retrieval effectiveness, rank ordering, and latency, but does not measure LLM summarization fidelity or synthetic hallucination rates.

---

## 3. Threats to External Validity (Generalizability)

### 3.1 Corpus Scale Boundaries (1,000 Chunks)
- In a 1,000-chunk index, retrieving top-20 candidates evaluates $2.0\%$ of the entire database.
- While this is a massive upgrade over the legacy 9-chunk toy corpus ($44.4\%$ retrieval ratio), production knowledge bases often contain 100,000 to 10,000,000 chunks (retrieval ratio $\le 0.0001\%$).
- Scaling to 10,000 and 100,000 chunks will introduce greater negative distractor density, which is expected to lower raw Precision@K while highlighting the discriminative power of cross-encoder reranking.

### 3.2 Single-Hop Query Topology
- All 100 evaluation queries are single-hop information retrieval tasks.
- The dataset does not test multi-document iterative reasoning, graph-augmented retrieval, or complex agentic tool-use pipelines.

### 3.3 Hardware & Latency Specificity
- All latency measurements reflect **CPU inference on an AMD64 12-core host using PyTorch 2.14.1+cpu**.
- In enterprise production environments with GPU acceleration (NVIDIA A10G / L4 / T4 with TensorRT-LLM or ONNX Runtime), cross-encoder reranking latency over 20 pairs would decrease from **~90 ms to ~5–10 ms**, significantly shifting the throughput-accuracy Pareto frontier.
