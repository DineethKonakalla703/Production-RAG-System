# RAG Evaluation Framework & Benchmark Methodology

## 1. Overview

Evaluation is an indispensable pillar of production Retrieval-Augmented Generation systems. This framework implements deterministic, reproducible metrics covering both **retrieval quality** and **generation quality**, as well as latency and error rates.

The framework runs offline against a curated gold-standard benchmark (`data/evaluation/dataset.json`), avoiding dependency on subjective or uncalibrated external scoring.

---

## 2. Evaluation Metrics

### 2.1 Retrieval Metrics

#### Precision@k
Measures the proportion of retrieved chunks that are genuinely relevant to the query:
$$\text{Precision@k} = \frac{|\text{Relevant Chunks Retrieved}|}{k}$$
- A retrieved chunk is deemed relevant if its source filename matches the expected document or contains expected passage text.
- For queries marked as out-of-domain (`is_insufficient_context=True`), retrieving 0 chunks yields $\text{Precision@k} = 1.0$.

#### Recall@k
Measures the proportion of expected knowledge retrieved:
$$\text{Recall@k} = \begin{cases} 1.0 & \text{if at least one relevant passage is in top-}k \\ 0.0 & \text{otherwise} \end{cases}$$

#### Mean Reciprocal Rank (MRR)
Measures where the first relevant passage appears in the ranked list of retrieved chunks:
$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
Where $\text{rank}_i$ is the 1-based index of the first relevant chunk in the retrieval result. If no relevant chunk is retrieved, reciprocal rank is $0.0$.

---

### 2.2 Answer Quality & Faithfulness Metrics

#### Groundedness (Faithfulness)
Measures the degree to which factual statements in the generated answer are grounded in the retrieved context:
- Answers are segmented into constituent sentences.
- Each factual statement is verified against the vocabulary and n-gram overlap of the retrieved context.
- Answers acknowledging insufficient context are awarded $1.0$ (faithful refusal).

#### Relevance Score
Measures whether the generated answer accurately answers the user's question:
- Assesses coverage of predefined `key_facts` ($70\%$ weight).
- Measures content token overlap with the gold-standard answer ($30\%$ weight).
- For adversarial/out-of-domain questions, returning an insufficient-context refusal yields $1.0$.

#### Citation Correctness
Verifies the integrity of generated citations:
- Every `[Source X]` reference must correspond to an actual retrieved chunk present in `retrieved_chunks`.
- Checks for valid chunk IDs and source filenames.
- Returns $1.0$ if all citations are valid, $0.0$ if any citation is fabricated or unmapped.

#### Insufficient-Context Accuracy
Calculates the accuracy of the system in declining to answer queries when evidence is absent or out-of-domain.
$$\text{Accuracy}_{\text{insufficient}} = \frac{|\text{Correctly Declined Queries}|}{|\text{Total Out-of-Domain Queries}|}$$

---

### 2.3 Latency & Operational Metrics
- **Average Retrieval Latency (ms)**: Time taken to embed query and search ChromaDB.
- **Average Generation Latency (ms)**: Time taken by LLM to synthesize answer.
- **Average Total Latency (ms)**: End-to-end request duration.
- **Error Rate (%)**: Proportion of evaluation queries that raised unhandled exceptions.

---

## 3. Evaluation Dataset Structure

Each sample in `data/evaluation/dataset.json` follows this schema:

```json
{
  "id": "eval-001",
  "question": "What is the token expiration time for Acme Cloud Platform authentication?",
  "expected_document": "acme_platform_architecture.md",
  "expected_passages": [
    "JWT tokens have a strict expiration window of 15 minutes"
  ],
  "expected_answer": "JWT tokens expire after 15 minutes.",
  "key_facts": ["15 minutes", "JWT"],
  "is_insufficient_context": false
}
```

---

## 4. How to Run the Benchmark

### Via CLI:
```bash
python scripts/run_evaluation.py --top-k 4
```

### Via REST API:
```bash
curl -X POST http://127.0.0.1:8000/evaluation/run \
  -H "Content-Type: application/json" \
  -d '{"top_k": 4}'
```

### Via Streamlit UI:
1. Open the UI at `http://localhost:8501`.
2. Navigate to **📊 Evaluation Dashboard**.
3. Click **🚀 Run Evaluation Benchmark**.
4. Inspect aggregate scorecards and sample-by-sample breakdowns.

---

## 5. Result Persistence

Every evaluation execution generates a persistent JSON record in `data/evaluation/results/eval_<timestamp>_<id>.json`. This allows tracking historical runs across different models, chunk sizes, and embedding strategies.
