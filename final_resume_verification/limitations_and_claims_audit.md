# Limitations & Claims Audit: Defensible vs. Qualified vs. Disallowed Claims

**Document Purpose:** Independent audit classification of all potential resume claims, establishing strict boundaries between empirically verified achievements, claims requiring qualification, and claims that must not be made.  
**Auditor:** Senior RAG Engineer & Independent Resume Verification Auditor  
**Date:** November 22, 2026  

---

## 1. Executive Claim Classification Scorecard

```
================================ CLAIMS AUDIT CLASSIFICATION ================================
Category A: FULLY DEFENSIBLE CLAIMS (100% Empirically Verified)            -> 7 Claims
Category B: CLAIMS REQUIRING TECHNICAL QUALIFICATION (Context Required)   -> 4 Claims
Category C: DISALLOWED CLAIMS (Not Measured / Misleading / No Evidence)    -> 5 Claims
=============================================================================================
```

---

## 2. Category A: Fully Defensible Claims (100% Empirically Verified)

These claims are supported directly by raw CSV files, database records, and statistical proofs:

| Claim Statement | Exact Measured Value | Verification Evidence File | Status |
|---|:---:|---|:---:|
| **Multi-Stage Hybrid Architecture** | BM25 + ChromaDB Dense + RRF + Cross-Encoder | [`app/services/retrieval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/retrieval.py), [`app/services/reranker.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/reranker.py) | **FULLY DEFENSIBLE** |
| **Precision@1 (Top-1 Accuracy)** | **85.00%** (68 / 80 queries) | [`retrieval_benchmark_results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/retrieval_benchmark_results.csv#L6) (row 5) | **FULLY DEFENSIBLE** |
| **Hit Rate@5 (Answerables)** | **98.75%** (79 / 80 queries) | [`retrieval_benchmark_results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/retrieval_benchmark_results.csv#L6) (row 5) | **FULLY DEFENSIBLE** |
| **Mean Reciprocal Rank (MRR@10)**| **0.9135** (Primary) / **0.9260** (Answer-bearing) | [`retrieval_benchmark_results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/retrieval_benchmark_results.csv#L6) (row 5) | **FULLY DEFENSIBLE** |
| **Relative MRR Gain over Dense** | **+22.1%** ($0.7483 \to 0.9135$) | [`statistical_analysis.md`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/statistical_analysis.md#L30) | **FULLY DEFENSIBLE** |
| **Statistical Significance** | **$p = 5.15 \times 10^{-5}$** ($p < 0.001$), Wilcoxon | [`statistical_analysis.md`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/statistical_analysis.md#L30) | **FULLY DEFENSIBLE** |
| **Indexing Throughput on CPU** | **30.30 passages / second** | [`ingestion_statistics.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/ingestion_statistics.csv#L2) | **FULLY DEFENSIBLE** |

---

## 3. Category B: Claims Requiring Technical Qualification

These claims are true, but must be accompanied by explicit context to avoid misleading technical interviewers:

| Claim Statement | Measured Reality | Required Technical Qualification |
|---|---|---|
| **"Hybrid Retrieval Latency: 22.7 ms"** | 22.73 ms mean (P50: 22.55 ms) | Must specify that this is **in-process hybrid retrieval (BM25 + Dense + RRF)**. If neural cross-encoder reranking is included, total latency is **113.54 ms mean (P50: 105.77 ms, P95: 167.32 ms)**. |
| **"MRR: 0.914 vs. 0.731"** | 0.9135 on 80 answerables; 0.7308 across all 100 queries | Must specify that **0.914 is evaluated over answerable queries**; 0.731 is the overall benchmark score when 20 unanswerable negative controls are penalized with 0.0 reciprocal rank. |
| **"Incomplete Relevance Judgments"** | Primary MRR: 0.9135; Answer-Bearing MRR: 0.9260 | Must note that canonical SQuAD labels designate 1 passage; related passages containing the factual answer raise MRR slightly. |
| **"Storage Footprint: 12.56 MB"** | 12.56 MB on physical disk | Clarify that this is the storage footprint for the **1,000-passage benchmark index** in ChromaDB SQLite. |

---

## 4. Category C: Disallowed Claims (Not Measured / Misleading / No Evidence)

In accordance with strict auditor standards, **the following claims must NOT appear on your resume**:

| Disallowed Claim | Why It Is Disallowed | Auditor Action |
|---|---|---|
| **"99.44% Official RAGAS Faithfulness"** | The official `ragas` library was **never installed**. The 99.44% score from earlier benchmarks was an artifact of `DeterministicMockLLM` extracting verbatim sentences, scored by a custom token-overlap heuristic. | **STRICTLY PROHIBITED.** Do not mention official RAGAS or 99.44% faithfulness. |
| **"End-to-End Generation Accuracy"** | Real generative LLM answering was **not executed** in the 1,000-chunk benchmark (to honor the zero paid API call constraint). | **STRICTLY PROHIBITED.** Report retrieval and ranking accuracy only. |
| **"Tested on 10,000 / 100,000 Chunks"** | The project stopped at the 1,000-chunk benchmark. The larger benchmarks were prepared but not executed. | **STRICTLY PROHIBITED.** State clearly that the benchmark corpus size is 1,000 passages. |
| **"Production Cloud Scalability"** | The system was tested locally on a single 12-core CPU host with ChromaDB SQLite; no multi-node Kubernetes cluster or distributed load testing was run. | **STRICTLY PROHIBITED.** Frame as high-throughput in-process architecture rather than distributed cloud infrastructure. |
| **"100% Retrieval Recall"** | Recall on answerables is **98.75%** (79/80). | **STRICTLY PROHIBITED.** State 98.75% Hit Rate@5 or 98.75% Recall@20. |

---

## 5. Summary Scorecard for Resume Review

```
========================================================================================
RESUME AUDIT CONCLUSION:
By restricting claims strictly to Category A (with appropriate Category B qualifications)
and completely eliminating Category C, your resume will be 100% empirically defensible,
scientifically transparent, and completely unassailable in Senior AI Engineer interviews.
========================================================================================
```
