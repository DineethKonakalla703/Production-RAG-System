# Benchmark Reproduction Guide

This guide documents how to reproduce the **1,000-passage SQuAD v2.0 Dev benchmark**, the **5,000-passage SQuAD v2.0 Train held-out benchmark**, and the **Fresh 2,000-passage Disjoint Abstention evaluation** through `app/services/`.

---

## 1. Prerequisites & Neural Model Cache

- Python 3.11 or 3.12 with `requirements.txt` (`scipy`, `pandas`, `numpy` included).
- Pre-cache the exact neural models prior to offline runs:
  ```bash
  python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-TinyBERT-L-2-v2')"
  ```
  - Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized; verified revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`)
  - Reranker model: `cross-encoder/ms-marco-TinyBERT-L-2-v2` (verified revision `81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc`)
- Ensure `.env` sets:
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

## 2. Reproducing the 1,000-Passage Dev Benchmark (SQuAD v2.0 Dev)

```bash
python large_scale_rag_evaluation/index_benchmark.py --scale small
python large_scale_rag_evaluation/run_retrieval_benchmark.py --scale small
```
- Uses `corpus_1000.json` (1,000 unique paragraphs, 31 articles, `seed=42`, manifest `dataset_manifest.json`) and `queries_100.json` (80 answerable + 20 unanswerable).
- Benchmark scripts invoke `retrieve_with_breakdown(..., score_threshold=0.0)` for pure ranking accuracy across all 5 strategies.
- Outputs: `retrieval_benchmark_results.csv`, `per_query_metrics.csv`, `latency_and_scalability.csv`, `statistical_analysis_unified.json`, `unanswerable_abstention_results.csv`.

---

## 3. Reproducing the 5,000-Passage Held-Out Benchmark (SQuAD v2.0 Train)

```bash
# Step 1 (if raw splits not yet downloaded):
python large_scale_rag_evaluation/prepare_5k_benchmark.py

# Step 2: Index and evaluate via app.services.*
python large_scale_rag_evaluation/index_benchmark.py --scale medium_5k
python large_scale_rag_evaluation/run_retrieval_benchmark.py --scale medium_5k
```
- Uses `corpus_5000.json` (5,000 unique passages, 95 articles, `seed=1042`, 0 overlap with 1k dev) and `queries_600.json` (500 answerable + 100 unanswerable, `dataset_manifest_5k.json`).
- Outputs: `retrieval_benchmark_results_5k.csv`, `per_query_metrics_5k.csv`, `latency_and_scalability_5k.csv`, `statistical_analysis_5k.json`, `unanswerable_abstention_results_5k.csv`.
- **Comparative Result Note:** Linear fusion (`77.40%` P@1, `58.02 ms` P50) ties full TinyBERT reranking (`77.40%` P@1, `127.06 ms` P50) on rank-1 precision with lower median latency; reranking gains concentrate in top-5 recall (`93.40%` vs `90.60%`) and `MRR@10` (`0.8485` vs `0.8310`). Live OpenAI generation evaluation remains pending credentials.

---

## 4. Reproducing the Application-Level Abstention Evaluation (1k Dev, 5k Regression, Fresh 2k Disjoint Held-Out)

```bash
python large_scale_rag_evaluation/evaluate_abstention.py
```
- Builds/loads `corpus_fresh_2000.json` (`2,000` passages, `51` unused SQuAD v2.0 train articles, `seed=202612`) and `queries_fresh_300.json` (`200` answerable + `50` adversarial SQuAD unanswerables + `50` out-of-domain queries, frozen in `dataset_manifest_fresh.json`).
- Compares legacy (`threshold=0.20`) vs calibrated combined abstention (`SIMILARITY_SCORE_THRESHOLD=0.05`, `min_dense=0.28` or `min_lex=0.20`), writing `abstention_mechanism_evaluation.csv`.
- **Methodological & Verification Disclosures:** Parameters (`0.05`, `0.28`, `0.20`) were selected manually on `1k_dev` (no standalone threshold-calibration sweep script was independently reproduced); on `fresh_2k_disjoint_heldout`, adversarial entity-matched abstention declined from `22.00%` (`11/50`) to `18.00%` (`9/50`), verified from aggregate CSV outputs (`abstention_mechanism_evaluation.csv`, without per-query rows); and the `5k` split is labeled strictly as a regression evaluation.

---

## 5. Metric Definitions

- **Precision@1:** Fraction of answerable queries whose top-1 retrieved passage ID matches `ground_truth_passage_id` (before vs after abstention reported explicitly).
- **Hit Rate@5 / Recall@5:** Fraction of answerable queries where `ground_truth_passage_id` appears in the top-5 retrieved candidates (identical for single-gold-passage SQuAD annotations).
- **MRR@10:** Mean of $\frac{1}{\text{rank}}$ for the gold passage when $\text{rank} \le 10$ (0 otherwise).
- **nDCG@5:** Normalized Discounted Cumulative Gain at cutoff 5 using binary passage-ID relevance.
- **Abstention vs False-Refusal Trade-off:** Separately tracks OOD abstention rate (`46/50`), adversarial entity-matched abstention rate (`9/50`), and answerable false-refusal rate (`20/200`) on `fresh_2k_disjoint_heldout`.
