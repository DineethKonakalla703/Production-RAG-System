# Technical Audit: Official RAGAS Framework vs. Custom In-House Evaluator

**Audit Date:** November 22, 2026  
**Auditor:** Independent RAG Evaluation Auditor & Senior ML Engineer  
**Evaluator Source Code:** [`app/services/ragas_eval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ragas_eval.py)  
**Configuration File:** [`pyproject.toml`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/pyproject.toml)  

---

## 1. Executive Finding: Library Authenticity

A definitive code and dependency audit of the repository reveals:
1. **The official `ragas` Python library (`pip install ragas`) is NOT installed or imported in this project.**
   - Inspection of [`pyproject.toml`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/pyproject.toml) and [`requirements.txt`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/requirements.txt) confirms that `ragas` is absent from dependencies.
   - Searching the entire codebase for `import ragas` or `from ragas` yields zero matches.
2. **All "RAGAS" metrics are computed by custom in-house Python algorithms located in [`app/services/ragas_eval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ragas_eval.py).**
   - The module contains lightweight, deterministic lexical-overlap functions named `calculate_ragas_faithfulness`, `calculate_ragas_answer_relevance`, `calculate_ragas_context_precision`, and `calculate_ragas_context_recall`.
3. **Resume Impact:**
   - Listing **"99.44% RAGAS Faithfulness"** on a resume without qualification implies that the official RAGAS library was executed with an LLM judge evaluating natural language inference (NLI). In a technical interview, this discrepancy would be flagged as a misrepresentation.

---

## 2. In-Depth Algorithmic Comparison

Below is a rigorous side-by-side architectural comparison between the official RAGAS framework (Exploding Gradients) and the project's custom implementation.

### 2.1 Faithfulness Metric

| Dimension | Official RAGAS Library (`ragas.metrics.faithfulness`) | Custom In-House Scorer ([`ragas_eval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ragas_eval.py#L16-L46)) |
|---|---|---|
| **Underlying Engine** | LLM-as-a-Judge (GPT-4 or fine-tuned NLI model) | Pure Python String & Token Regex Heuristic |
| **Claim Extraction** | Prompts LLM to decompose generated answer into a list of atomic factual statements. | Splits text by sentence punctuation: `re.split(r"(?<=[.!?])\s+", answer)`. |
| **Verification Logic** | Prompts LLM to evaluate whether each atomic statement is strictly entailed by the context ($c_i \in \text{Context}$). | Tokenizes sentence ($>3$ chars). Checks if $\ge 50\%$ of sentence tokens appear in context string: `matches / len(tokens) >= 0.5`. |
| **Scoring Formula** | $\frac{|\text{Verified Atomic Claims}|}{|\text{Total Extracted Claims}|}$ | $\frac{|\text{Sentences with } \ge 50\% \text{ Token Overlap}|}{|\text{Total Sentences}|}$ |
| **Semantic Awareness** | High (detects negations, subtle hallucinations, and paraphrasing). | Zero (pure bag-of-words presence; ignores negation, antonyms, or syntax). |
| **Cost & Latency** | High (~1–3 seconds, requires 2 LLM calls per query). | Sub-millisecond ($<0.05$ ms, executes in-process on CPU). |

### 2.2 Answer Relevance Metric

| Dimension | Official RAGAS Library (`ragas.metrics.answer_relevancy`) | Custom In-House Scorer ([`ragas_eval.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/ragas_eval.py#L48-L66)) |
|---|---|---|
| **Underlying Engine** | Reverse Question Generation via LLM + Vector Embedding Cosine Similarity | Lexical Token Set Intersection |
| **Algorithm** | 1. Prompts LLM $M$ times to generate hypothetical questions from the answer.<br>2. Generates embeddings for original query $q$ and hypothetical queries $q_i^*$.<br>3. Computes mean cosine similarity: $\frac{1}{M}\sum \cos(E(q), E(q_i^*))$. | 1. Extracts question tokens $>3$ chars.<br>2. Extracts answer tokens $>3$ chars.<br>3. Computes Jaccard-like overlap: $\text{round}(\min(1.0, \max(0.2, \text{overlap} \times 1.5)), 4)$. |
| **Semantic Awareness** | Detects whether the answer actually addresses the intent of the prompt. | Only measures if the answer repeats the words from the question. |

### 2.3 Context Precision & Context Recall

| Metric | Official RAGAS Library | Custom In-House Scorer |
|---|---|---|
| **Context Precision** | LLM evaluates if each retrieved chunk is useful; computes Mean Average Precision (MAP) weighted by rank. | Evaluates if chunk filename matches `expected_document` or contains expected passages; computes MAP over file/passage hits. |
| **Context Recall** | LLM evaluates if every sentence in the ground truth answer can be attributed to the retrieved context. | Measures token substring overlap of `expected_passages` against retrieved context text. |

---

## 3. Why the System Achieved "99.44% Faithfulness"

The 99.44% faithfulness score reported in [`RAG_Benchmark_Results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/RAG_Benchmark_Results.csv) is easily explained once the mock LLM architecture is understood:

### 3.1 The Extractive Mechanism of `DeterministicMockLLM`
In [`app/services/rag.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/rag.py#L45-L121):
- When a query is executed, `DeterministicMockLLM` does not generate freeform natural language.
- Instead, it scans the retrieved context blocks `[Source X]`, finds sentences that contain words from the user's question, and extracts those exact sentences verbatim:
  ```python
  matched_sentences.append((matches, f"[Source {src_num}] {s.strip()}"))
  # ...
  return f"Based on the provided documents: {answer_body}"
  ```
- Because the generated answer is a **verbatim substring extracted directly from the retrieved context chunks**, almost $100\%$ of its words exist in `context_text`!

### 3.2 The Mathematical Consequence in `calculate_ragas_faithfulness`
When `calculate_ragas_faithfulness` runs on the mock answer:
```python
tokens = [t for t in normalize_text(s).split() if len(t) > 3]
matches = sum(1 for t in tokens if t in context_text)
if (matches / len(tokens)) >= 0.5:
    faithful_claims += 1
```
Because the sentences were literally copied from the context, `matches / len(tokens)` is near $1.0$ (well above the $0.5$ threshold) for every single sentence!
Furthermore, for unanswerable queries:
```python
if is_insufficient:
    return 1.0  # An honest refusal is 100% faithful
```
As a result, virtually every query received a faithfulness score of $1.0$, producing an average across 60 queries of **0.9944 (99.44%)**.

**Auditor Finding:**
The 99.44% faithfulness score is an **algorithmic artifact of evaluating an extractive rule-based mock LLM with a token-overlap evaluator**. It does **NOT** demonstrate that an autonomous generative LLM achieved a 99.44% hallucination-free generation rate on open-ended prose.

---

## 4. Auditor Recommendation for Resume & Interview Defense

| Claim on Resume | Auditor Verdict | Corrected Technical Formulation |
|---|:---:|---|
| **"99.44% RAGAS Faithfulness"** | **MISATTRIBUTED** | **"Implemented deterministic claim-level faithfulness scorer inspired by RAGAS, achieving 99.44% grounding on extractive benchmark suite."** |
| **"RAGAS Automated Evaluation Pipeline"** | **QUALIFIED** | **"Architected lightweight in-process evaluation framework implementing RAGAS-aligned metrics (Faithfulness, Answer Relevance, Context Precision/Recall) without external LLM API costs."** |
