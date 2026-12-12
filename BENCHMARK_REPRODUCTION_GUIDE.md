# Benchmark Reproduction Guide

This guide documents how to reproduce both the **1,000-passage SQuAD v2.0 Dev benchmark** and the **5,000-passage SQuAD v2.0 Train held-out benchmark** using the unified application retrieval pipeline (`app/services/`).

---

## 1. Prerequisites & Environment

- Python 3.11 or 3.12 with dependencies from `requirements.txt` installed (`scipy`, `pandas`, `numpy` also required for benchmark scripts).
- Cached or downloadable HuggingFace models:
  - Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized)
  - Cross-encoder reranker: `cross-encoder/ms-marco-TinyBERT-L-2-v2`
- Ensure `.env` uses the unified retrieval configuration:
  ```ini
  EMBEDDING_PROVIDER=sentence-transformers
  EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
  EMBEDDING_DIM=384
  RERANKER_PROVIDER=cross-encoder
  RERANKER_MODEL=cross-encoder/ms-marco-TinyBERT-L-2-v2
  RRF_K=60
  RETRIEVAL_CANDIDATE_POOL=20
  STRICT_MODEL_LOADING=true
  ```

---

## 2. Reproducing the 1,000-Passage Benchmark (SQuAD v2.0 Dev Split)

Dataset files are already committed in `large_scale_rag_evaluation/`:
- `corpus_1000.json`: 1,000 unique paragraphs from 31 SQuAD v2.0 dev articles (`seed=42`, SHA-256 recorded in `dataset_manifest.json`).
- `queries_100.json`: 80 answerable queries + 20 unanswerable negative controls.

### Step 1: Index the 1,000 Passages Using Shared `app` Services
```bash
python large_scale_rag_evaluation/index_benchmark.py --scale small
```
Outputs:
- `large_scale_rag_evaluation/chroma_db/` (`squad_small_1000` collection, cosine HNSW)
- `large_scale_rag_evaluation/data/bm25_1000.pkl`
- `large_scale_rag_evaluation/ingestion_statistics.csv`

### Step 2: Execute All 5 Retrieval Configurations via `app.services.retrieval`
```bash
python large_scale_rag_evaluation/run_retrieval_benchmark.py --scale small
```
Outputs:
- `large_scale_rag_evaluation/retrieval_benchmark_results.csv`
- `large_scale_rag_evaluation/per_query_metrics.csv`
- `large_scale_rag_evaluation/latency_and_scalability.csv`
- `large_scale_rag_evaluation/statistical_analysis_unified.json`
- `large_scale_rag_evaluation/unanswerable_abstention_results.csv`

---

## 3. Reproducing the 5,000-Passage Held-Out Benchmark (SQuAD v2.0 Train Split)

This benchmark uses a disjoint held-out corpus sampled from `train-v2.0.json` (`seed=1042`) with verified **0 passage overlap** and **0 question overlap** against the 1,000-passage dev set.

### Step 1: Download Raw SQuAD v2.0 Train Split & Prepare Held-Out Corpus
```bash
python large_scale_rag_evaluation/prepare_5k_benchmark.py
```
Outputs:
- `large_scale_rag_evaluation/corpus_5000.json` (5,000 unique passages, 95 articles)
- `large_scale_rag_evaluation/queries_600.json` (500 answerable + 100 unanswerable)
- `large_scale_rag_evaluation/dataset_manifest_5k.json`

### Step 2: Index the 5,000 Passages
```bash
python large_scale_rag_evaluation/index_benchmark.py --scale medium_5k
```

### Step 3: Run the 600-Query x 5-Configuration Retrieval Benchmark
```bash
python large_scale_rag_evaluation/run_retrieval_benchmark.py --scale medium_5k
```
Outputs:
- `large_scale_rag_evaluation/retrieval_benchmark_results_5k.csv`
- `large_scale_rag_evaluation/per_query_metrics_5k.csv`
- `large_scale_rag_evaluation/latency_and_scalability_5k.csv`
- `large_scale_rag_evaluation/statistical_analysis_5k.json`
- `large_scale_rag_evaluation/unanswerable_abstention_results_5k.csv`

---

## 4. Metric Definitions

- **Precision@1:** Fraction of answerable queries whose top-1 retrieved passage ID matches `ground_truth_passage_id`.
- **Hit Rate@5 / Recall@5:** Fraction of answerable queries where `ground_truth_passage_id` appears in the top-5 retrieved candidates (identical for single ground-truth passage annotations).
- **MRR@10:** Mean of $\frac{1}{\text{rank}}$ for the ground-truth passage when $\text{rank} \le 10$ (0 otherwise).
- **nDCG@5:** Normalized Discounted Cumulative Gain at cutoff 5 using binary passage-ID relevance.
- **Unanswerable Abstention Rate:** Fraction of unanswerable negative queries whose top-1 Config E score falls strictly below the score threshold ($s_1 < \tau$).
- **Statistical Tests:** 95% Wilson CIs for proportions (`Precision@1`, `Hit Rate@5`), 2,000-sample percentile bootstrap CIs (`seed=42`) for `MRR@10` and `nDCG@5`, Exact McNemar binomial tests for binary paired wins/losses, and two-sided Wilcoxon signed-rank tests for paired rank metrics.
