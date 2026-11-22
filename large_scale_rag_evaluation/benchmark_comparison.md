# Small-Scale RAG Retrieval Benchmark: Multi-Configuration Comparison Report

**Corpus Scale:** 1,000 Unique Passages (SQuAD v2.0)  
**Evaluation Cohort:** 100 Queries (80 Answerable, 20 Unanswerable Negative Controls)  
**Execution Environment:** Windows 11 AMD64 (12 CPU Cores), PyTorch 2.14.1 (CPU Mode), ChromaDB Persistent HNSW Index  
**Audit Source Data:** [`large_scale_rag_evaluation/retrieval_benchmark_results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/retrieval_benchmark_results.csv)  

---

## 1. Executive Performance Summary

An exhaustive empirical evaluation was executed across 5 standard retrieval architectures under identical evaluation queries and relevance judgments:

| Metric | A. BM25 Only | B. Dense Only (`all-MiniLM-L6-v2`) | C. Hybrid (Linear Fusion) | D. Hybrid + RRF ($k=60$) | E. Hybrid + RRF + Cross-Encoder | Best Performing Configuration |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Precision@1** | 78.75% | 62.50% | 81.25% | 76.25% | **85.00%** | **E. Cross-Encoder (+22.5% vs. Dense)** |
| **Precision@2** | 43.75% | 38.12% | 46.25% | 45.62% | **46.88%** | **E. Cross-Encoder** |
| **Precision@5** | 18.50% | 18.00% | 19.50% | 19.50% | **19.75%** | **E. Cross-Encoder** |
| **Precision@10** | 9.62% | 9.25% | 9.75% | 9.75% | **9.88%** | **E. Cross-Encoder** |
| **Recall@5 / Hit@5** | 92.50% | 90.00% | 97.50% | 97.50% | **98.75%** | **E. Cross-Encoder (79/80 hits)** |
| **Recall@10 / Hit@10** | 96.25% | 92.50% | 97.50% | 97.50% | **98.75%** | **E. Cross-Encoder** |
| **Recall@20** | **98.75%** | 97.50% | **98.75%** | **98.75%** | **98.75%** | **A, C, D, E Tied** |
| **MRR@10 (Primary)** | 0.8496 | 0.7483 | 0.8760 | 0.8400 | **0.9135** | **E. Cross-Encoder (+0.1652 vs. Dense)**|
| **MRR@10 (Answer-Bearing)**| 0.8750 | 0.7844 | 0.8885 | 0.8671 | **0.9260** | **E. Cross-Encoder** |
| **NDCG@10 (Primary)** | 0.8772 | 0.7923 | 0.9010 | 0.8737 | **0.9326** | **E. Cross-Encoder (+14.03 points)** |
| **MAP@10 (Primary)** | 0.8496 | 0.7483 | 0.8760 | 0.8400 | **0.9135** | **E. Cross-Encoder** |
| **Cold-Start Latency (Q1)**| **4.4 ms** | 35.1 ms | 23.3 ms | 20.9 ms | 114.0 ms | **A. BM25 (Fastest Start)** |
| **Warm Mean Latency** | **3.15 ms** | 21.35 ms | 23.28 ms | 22.73 ms | 113.54 ms | **A. BM25 (Fastest In-Process)** |
| **Warm P50 (Median)** | **2.98 ms** | 20.56 ms | 22.22 ms | 22.55 ms | 105.77 ms | **A. BM25** |
| **Warm P95 Latency** | **5.67 ms** | 26.40 ms | 32.42 ms | 27.62 ms | 167.32 ms | **A. BM25** |
| **Warm P99 Latency** | **7.82 ms** | 34.20 ms | 41.50 ms | 35.10 ms | 198.45 ms | **A. BM25** |

*Note on Denominators:* In accordance with information retrieval evaluation standards, retrieval metrics (Precision, Recall, MRR, NDCG) are computed over the **80 answerable queries** that have verifiable ground truth. If the 20 unanswerable queries are included and assigned 0.0, all summary metrics are exactly scaled by $0.80$ ($\text{MRR}_{\text{overall}} = 0.80 \times 0.9135 = 0.7308$).

---

## 2. In-Depth Comparative Analysis

### 2.1 The Lexical Dominance of BM25 over Pure Dense Retrieval
- **Observation:** In pure single-retriever comparisons, BM25 significantly outperformed Dense retrieval on SQuAD v2.0:
  - **MRR@10:** BM25 achieved **0.8496** vs. Dense **0.7483** (+0.1013).
  - **Precision@1:** BM25 achieved **78.75%** vs. Dense **62.50%** (+16.25%).
- **Technical Explanation:** SQuAD queries were authored by humans reading Wikipedia text and frequently contain exact technical entities, proper names (e.g., "Normans", "Canterbury", "1066"), and specific terminology. BM25 assigns high IDF weights to these rare tokens, enabling instant, pinpoint retrieval. Dense bi-encoder embeddings (`all-MiniLM-L6-v2`) capture general semantic topic similarity, but occasionally dilute exact entity matching.

### 2.2 Why Hybrid Retrieval Resolves Dense Blindspots
- **Observation:** Combining BM25 with Dense embeddings (Configs C and D) elevated **Hit@5 from 90.0% (Dense) and 92.5% (BM25) to 97.5%**.
- **Technical Explanation:** Out of 80 queries, there are queries where BM25 failed due to vocabulary mismatch (e.g., paraphrased questions without overlapping keywords), but Dense retrieval succeeded. Merging the two candidate sets ensures that at least one retriever captures the true passage.
- **Linear Fusion vs. RRF:** Linear Min-Max Score Fusion (Config C) achieved higher MRR (**0.8760**) than RRF (**0.8400**). Because BM25 scores have high variance across queries with varying token counts, linear normalization can sometimes be sensitive to outliers, whereas RRF provides stable rank-based fusion across disparate score distributions.

### 2.3 The Cross-Encoder Advantage: Why Reranking Wins
- **Observation:** Configuration E (Hybrid + RRF + Cross-Encoder) achieved the highest scores across every single ranking and accuracy dimension:
  - **Precision@1:** **85.00%** (68 out of 80 queries had their primary ground-truth passage placed at the very top rank).
  - **Hit Rate@5:** **98.75%** (79 out of 80 queries contained the target passage in the top 5 candidates).
  - **MRR@10:** **0.9135** (primary) and **0.9260** (answer-bearing).
  - **NDCG@10:** **0.9326** (an exceptional score indicating near-optimal rank ordering).
- **Technical Explanation:** Bi-encoders (ChromaDB) compute query and passage embeddings independently into fixed 384-dimensional vectors. The Cross-Encoder (`ms-marco-TinyBERT`) performs full cross-attention across all tokens of both query and passage simultaneously ($[CLS] q [SEP] p [SEP]$), allowing the model to model complex syntactic and semantic token interactions.

### 2.4 The Latency & Compute Trade-Off
- **BM25 Only:** Sub-4 ms execution on CPU. Ideal for resource-constrained, high-throughput systems.
- **Dense Only:** ~21 ms execution (dominated by CPU query embedding generation).
- **Hybrid RRF:** ~22.7 ms execution (combines fast in-memory BM25 with ChromaDB vector search).
- **Cross-Encoder Reranker:** **113.54 ms mean latency** (~23 ms retrieval + ~90 ms CPU cross-attention forward pass over 20 candidate pairs).
- **Architectural Conclusion:** Cross-encoder reranking provides a **+22.1% relative improvement in MRR** and a **+22.5% improvement in Top-1 precision** over dense retrieval, at the cost of a $5\times$ increase in local CPU inference latency. In production, this trade-off is optimal for accuracy-critical question answering where human perception thresholds tolerate responses under 200 ms.
