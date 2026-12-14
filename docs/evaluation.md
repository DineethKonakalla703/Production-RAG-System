# RAG Evaluation Framework & Benchmark Methodology

## 1. Evaluation Tracks (Strictly Separated)

To prevent conflating retrieval ranking accuracy, application-level abstention behavior, and offline mock answer heuristics, this repository separates three distinct tracks:

1. **Track A — Retrieval-Only SQuAD v2.0 Benchmarks (`large_scale_rag_evaluation/`)**
   - Uses real learned 384-d `all-MiniLM-L6-v2` embeddings, synchronized `BM25Okapi`, `RRF (k=60)`, and `ms-marco-TinyBERT-L-2-v2` via `app/services/retrieval.py` at `score_threshold=0.0`.
   - Evaluates **5 retrieval configurations** (`bm25_only`, `dense_only`, `hybrid_linear`, `hybrid_rrf`, `hybrid_rrf_rerank`) across **1,000 passages (SQuAD v2.0 Dev, 80 ans / 20 unans)** and **5,000 passages (disjoint SQuAD v2.0 Train, 500 ans / 100 unans)**.
   - Measures single-labeled-passage **Precision@1**, **Hit Rate@5**, **Recall@5**, **MRR@10**, **nDCG@5**, **P50/P95 latencies**, 95% confidence intervals, and paired statistical tests (McNemar & Wilcoxon).
   - **Latency vs Accuracy Trade-off:** On the 5,000-passage split, **Hybrid Linear Fusion (`77.40%` Precision@1, `58.02 ms` median latency) ties TinyBERT cross-encoder reranking (`77.40%` Precision@1, `127.06 ms` median latency)** at less than half the median latency; TinyBERT primarily improves deeper cutoffs (`Hit@5` `93.40%` vs `90.60%`, `MRR@10` `0.8485` vs `0.8310`).
   - **Methodological Disclosure:** SQuAD questions were written directly against their source paragraphs, which favors lexical overlap; each query labels one primary gold passage (`ground_truth_passage_id`), treating unannotated answer-bearing passages as non-primary misses.

2. **Track B — Application-Level Abstention Evaluation (`large_scale_rag_evaluation/evaluate_abstention.py`)**
   - Threshold selection (`SIMILARITY_SCORE_THRESHOLD=0.05` + `max_dense_score >= 0.28` or `top1_lexical_coverage >= 0.20`) was performed strictly on the **1k Dev split**; this manual threshold selection procedure was not independently reproduced via an automated hyperparameter sweep script.
   - Validated on a **Fresh Disjoint 2k Held-Out Set** (`corpus_fresh_2000.json`, `queries_fresh_300.json`: 200 answerable + 50 adversarial SQuAD unanswerable + 50 out-of-domain unanswerable, 0 overlap with 1k and 5k splits, frozen in `dataset_manifest_fresh.json` prior to execution). Note that adversarial SQuAD unanswerable abstention declined from `22.00%` (`11/50` at `0.20`) to `18.00%` (`9/50` at `0.05`), and fresh abstention metrics were verified from aggregate CSV outputs (`abstention_mechanism_evaluation.csv`, without saved per-query rows).
   - Re-evaluation against the previously examined **5k split** is strictly reported as a **regression evaluation**, not held-out validation.

3. **Track C — End-to-End Application QA Suite (`data/evaluation/dataset.json` + `scripts/run_evaluation.py`)**
   - Evaluates 60 sample questions over 3 internal sample files (`9` chunks total).
   - **Important Qualification:** When `LLM_PROVIDER="mock"`, answers come from deterministic sentence extraction (`DeterministicMockLLM`), and faithfulness/relevance scores reflect **custom lexical heuristics** (`app/services/heuristic_eval.py`)—**NOT** external RAGAS library scores or live OpenAI answer quality. Live OpenAI QA integration remains pending API credentials.

---

## 2. Custom Lexical Heuristics (`app/services/heuristic_eval.py`)

- `heuristic_faithfulness`: Ratio of answer sentences having $\ge 50\%$ keyword overlap (`len > 3`) with retrieved context.
- `heuristic_answer_relevance`: Rescaled token-overlap fraction between question and answer keywords.
- `heuristic_context_precision`: Rank-weighted precision against `expected_document` / `expected_passages`.
- `heuristic_context_recall`: Proportion of `expected_passages` / `key_facts` with $\ge 50\%$ token presence in retrieved context.

---

## 3. Running Track C (60-Item Application QA Suite)

```bash
python scripts/run_evaluation.py --top-k 4
```

Or via authenticated REST API:
```bash
curl -X POST http://127.0.0.1:8000/evaluation/run \
  -H "Authorization: Bearer $APP_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"top_k": 4}'
```
