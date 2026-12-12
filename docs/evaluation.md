# RAG Evaluation Framework & Benchmark Methodology

## 1. Two Distinct Evaluation Tracks

To prevent conflating retrieval accuracy with offline mock generation metrics, this repository strictly separates two evaluation tracks:

1. **Track A — Retrieval-Only SQuAD v2.0 Benchmarks (`large_scale_rag_evaluation/`)**
   - Uses real learned 384-d `all-MiniLM-L6-v2` embeddings, synchronized `BM25Okapi`, `RRF (k=60)`, and `ms-marco-TinyBERT-L-2-v2` via `app/services/retrieval.py`.
   - Evaluates **5 retrieval configurations** (`bm25_only`, `dense_only`, `hybrid_linear`, `hybrid_rrf`, `hybrid_rrf_rerank`) at both **1,000 passages (SQuAD v2.0 Dev)** and **5,000 passages (disjoint SQuAD v2.0 Train)**.
   - Measures strict passage-ID **Precision@1**, **Hit Rate@5**, **Recall@5**, **MRR@10**, **nDCG@5**, **Median (P50) & P95 latencies**, 95% confidence intervals, and paired statistical tests (McNemar & Wilcoxon).
   - Evaluates adversarial **unanswerable questions separately** via score-threshold abstention rates.

2. **Track B — End-to-End Application QA Suite (`data/evaluation/dataset.json` + `scripts/run_evaluation.py`)**
   - Evaluates 60 synthetic/sample-document questions over 3 internal sample files (9 chunks total).
   - **Important Qualification:** When `LLM_PROVIDER="mock"` (default offline mode), answers are produced by deterministic sentence-overlap extraction (`DeterministicMockLLM`), and answer-quality metrics reflect **custom lexical/token-overlap heuristics** (`app/services/heuristic_eval.py`)—**NOT** external RAGAS library scores or live OpenAI LLM performance.
   - When `LLM_PROVIDER="openai"` with valid credentials, open-ended questions are graded by `ChatOpenAI` with strict error propagation (no silent mock fallback).

---

## 2. Custom Lexical Heuristics (`app/services/heuristic_eval.py`)

Previously labeled with RAGAS metric names, these functions are deterministic lexical heuristics inspired by standard RAG evaluation dimensions:

- `heuristic_faithfulness`: Ratio of answer sentences having $\ge 50\%$ keyword overlap (`len > 3`) with retrieved context.
- `heuristic_answer_relevance`: Rescaled token-overlap fraction between question and answer keywords.
- `heuristic_context_precision`: Rank-weighted precision against `expected_document` / `expected_passages`.
- `heuristic_context_recall`: Proportion of `expected_passages` / `key_facts` with $\ge 50\%$ token presence in retrieved context.

---

## 3. Running Track B (60-Item Application QA Suite)

```bash
python scripts/run_evaluation.py --top-k 4
```

Or via REST API:
```bash
curl -X POST http://127.0.0.1:8000/evaluation/run -H "Content-Type: application/json" -d '{"top_k": 4}'
```

Or via Streamlit UI: **Evaluation Dashboard -> End-to-End App QA Runs**.
