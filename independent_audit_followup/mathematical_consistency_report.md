# Independent RAG Evaluation Audit: Mathematical Consistency & Retrieval Metric Proofs

**Audit Date:** November 22, 2026  
**Auditor:** Independent RAG Evaluation Auditor & Senior ML Engineer  
**Scope:** Investigation of MRR, Precision@K, Hit Rate, and Recall formulations in the "Production RAG System with Telemetry & Evaluation"  
**Repository Working Directory:** [`d:/dineth lakshmi/Documents/projects_/rag_system_for_evaluation`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation)  

---

## Executive Summary of Findings

1. **The MRR Mathematical Proof:**
   - The reported overall MRR of **0.7667** (0.767 on resume) and the answerable-subset MRR of **0.9583** are **mathematically identical measurements** under different denominators.
   - For all 60 queries, the 12 unanswerable queries were assigned a reciprocal rank of $0.0$.
   - The exact relationship is:
     $$\text{MRR}_{\text{overall}} = \frac{48}{60} \times \text{MRR}_{\text{answerable}} = 0.80 \times 0.958333... = \mathbf{0.766666...} \approx \mathbf{0.767}$$
2. **The 83.3% Rank-1 Hit Rate Incompatibility:**
   - The claim of an **"83.3% rank-1 hit rate"** is **mathematically impossible** if $\text{MRR}_{\text{answerable}} = 0.9583$ or $\text{MRR}_{\text{overall}} = 0.7667$.
   - To achieve $\text{MRR}_{\text{answerable}} = 0.9583$ across 48 queries, exactly **44 queries must be at Rank 1** and **4 queries at Rank 2**.
   - This corresponds to a **91.67% rank-1 hit rate** on answerables ($44/48$), or **73.33%** across all 60 queries ($44/60$).
   - An 83.33% rank-1 hit rate ($40/48$) yields an MRR of at most $\frac{40 \times 1.0 + 8 \times 0.5}{48} = \mathbf{0.9167}$ (overall 0.7333). The 83.3% figure was an unverified clerical artifact.
3. **File-Level vs. Strict Passage-Level Evaluation:**
   - In [`RAG_Evaluation_Results/benchmark_runner.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/benchmark_runner.py#L255), relevance was evaluated as:
     ```python
     hit = (chk.filename == ex.expected_document) or any(
         p.lower() in chk.content.lower() for p in ex.expected_passages
     )
     ```
   - Because the indexed corpus contains only 3 documents split into 9 total chunks, checking `chk.filename == ex.expected_document` counts *any* chunk from the target file as relevant.
   - Under **strict passage-level substring matching** against `expected_passages`:
     - **Passage MRR (Answerables):** **0.6840** (vs. 0.9583 file-level)
     - **Passage MRR (All 60):** **0.5472** (vs. 0.7667 file-level)
     - **Passage Rank-1 Hits:** 31 / 48 (64.58%)
     - **Passage Hits in Top-4:** 35 / 48 (72.92%)
     - **Zero Passage Hits in Top-4:** 13 / 48 (27.08%)
4. **Precision@K & Recall Formulation:**
   - Precision@4 = **37.08%** across all 60 queries ($22.25 / 60$). On the 48 answerable queries, Precision@4 = **46.35%** ($22.25 / 48$).
   - Precision@2 = **58.33%** across all 60 queries ($35.0 / 60$). On the 48 answerable queries, Precision@2 = **72.92%** ($35.0 / 48$).
   - The reported "Recall: 80%" in [`RAG_Benchmark_Results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/RAG_Benchmark_Results.csv) was actually the **binary query success rate across the entire dataset** ($48/60 = 0.80$). It did not measure fraction of ground-truth passages retrieved.

---

## 1. Deep Dive: Mean Reciprocal Rank (MRR) Investigation

### 1.1 Formula and Implementation Audit
In information retrieval, Mean Reciprocal Rank is defined as:
$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
where $\text{rank}_i$ is the position of the *first relevant passage* returned for query $i$. If no relevant passage is returned within the top-$K$, $\frac{1}{\text{rank}_i} = 0$.

In [`RAG_Evaluation_Results/benchmark_runner.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/benchmark_runner.py#L242-L268):
```python
if not ex.expected_document:
    p_at_k = 1.0 if k_val == 0 else 0.0
    r_at_k = 1.0 if k_val == 0 else 0.0
    rr = 1.0 if k_val == 0 else 0.0
else:
    # ... checks hits ...
    rr = 1.0 / rank  # for first hit
```
Because the system always returns $K=4$ chunks, for the 12 unanswerable queries (`expected_document is None`), `k_val == 4`, so `rr = 0.0`.

### 1.2 Mathematical Proof of Equivalence
Let $Q_{\text{ans}}$ be the set of 48 answerable queries, and $Q_{\text{unans}}$ be the set of 12 unanswerable queries ($|Q| = 60$).

$$\text{MRR}_{\text{overall}} = \frac{1}{60} \left[ \sum_{q \in Q_{\text{ans}}} \text{RR}(q) + \sum_{q \in Q_{\text{unans}}} \text{RR}(q) \right]$$

Since $\text{RR}(q) = 0.0$ for all $q \in Q_{\text{unans}}$:
$$\text{MRR}_{\text{overall}} = \frac{1}{60} \sum_{q \in Q_{\text{ans}}} \text{RR}(q) = \frac{48}{60} \left( \frac{1}{48} \sum_{q \in Q_{\text{ans}}} \text{RR}(q) \right) = 0.80 \times \text{MRR}_{\text{ans}}$$

Given $\text{MRR}_{\text{ans}} = \frac{46.0}{48} = 0.958333...$:
$$\text{MRR}_{\text{overall}} = 0.80 \times 0.958333... = \frac{46.0}{60} = \mathbf{0.766666...} \approx \mathbf{0.767}$$

Both numbers are empirically correct, but represent different evaluation cohorts:
- **0.7667:** MRR across the entire 60-question test suite, where unanswerables are penalized with $\text{RR} = 0$.
- **0.9583:** MRR strictly over the 48 queries that have ground-truth documents.

### 1.3 Mathematical Proof of the 83.3% Rank-1 Incompatibility
The previous audit or resume notes mentioned an "83.3% Rank-1 hit rate". We now prove this is mathematically incompatible with $\text{MRR}_{\text{ans}} = 0.9583$.

Let $n_1, n_2, n_3, n_4$ be the number of queries whose first relevant chunk appears at ranks 1, 2, 3, 4 respectively, with $n_0$ having no hit.
$$\sum_{r=1}^{4} \frac{n_r}{r} = 46.0, \quad \text{where } \sum_{r=0}^{4} n_r = 48$$

Since $n_r \ge 0$ are non-negative integers:
- If $n_1 = 40$ ($40/48 = 83.33\%$):
  The maximum possible sum of reciprocal ranks occurs when all remaining 8 queries hit at Rank 2:
  $$\text{Max Sum} = 40(1.0) + 8(0.5) = 40 + 4 = 44.0$$
  $$\text{Max MRR} = \frac{44.0}{48} = \mathbf{0.9167} \quad (\text{Overall } 44/60 = \mathbf{0.7333})$$
  This is strictly less than 46.0 / 0.9583!
- To achieve a sum of 46.0:
  $$n_1 + 0.5 n_2 + 0.333 n_3 + 0.25 n_4 = 46.0$$
  If $n_3 = n_4 = 0$:
  $$n_1 + 0.5(48 - n_1) = 46.0 \implies 0.5 n_1 + 24 = 46.0 \implies 0.5 n_1 = 22 \implies \mathbf{n_1 = 44, n_2 = 4}$$

**Empirical Verification:**
Execution of the pipeline on all 48 answerable queries confirms the exact rank distribution:
- **Rank 1:** Exactly **44 queries** ($\text{RR} = 1.0$)
- **Rank 2:** Exactly **4 queries** ($\text{RR} = 0.5$)
- **Rank 3:** 0 queries
- **Rank 4:** 0 queries
- **No Hit:** 0 queries

Therefore:
$$\text{Rank-1 Hit Rate on Answerables} = \frac{44}{48} = \mathbf{91.67\%}$$
$$\text{Rank-1 Hit Rate Overall} = \frac{44}{60} = \mathbf{73.33\%}$$

The reported "83.3%" was derived either from $50/60 = 83.33\%$ or $40/48 = 83.33\%$, both of which are false artifacts. The true rank-1 hit rate is **91.67%** (answerables) or **73.33%** (overall).

---

## 2. File-Level vs. Strict Passage-Level Relevance Analysis

A critical methodological disclosure required for peer review and senior technical interviews is the definition of a "relevant hit."

### 2.1 The Two Relevance Definitions

| Relevance Type | Definition | Implementation Code |
|---|---|---|
| **File-Level (Coarse)** | Retrieved chunk comes from the target document filename (`expected_document`). | `chk.filename == ex.expected_document` |
| **Passage-Level (Strict)** | Retrieved chunk contains at least one ground-truth substring in `expected_passages`. | `any(p.lower() in chk.content.lower() for p in ex.expected_passages)` |

### 2.2 Empirical Metric Divergence

Evaluating the full pipeline (Hybrid BM25 + Dense RRF + TinyBERT Cross-Encoder, $K=4$) under both definitions yields:

| Metric | File-Level Matching (Reported) | Strict Passage Matching (True) | Divergence / Delta |
|---|:---:|:---:|:---:|
| **MRR (Answerables, N=48)** | **0.9583** | **0.6840** | -0.2743 (-28.6%) |
| **MRR (All Queries, N=60)** | **0.7667** | **0.5472** | -0.2195 (-28.6%) |
| **Rank 1 Hits (Answerables)** | 44 / 48 (91.67%) | 31 / 48 (64.58%) | -13 queries (-27.1%) |
| **Rank 2 Hits (Answerables)** | 4 / 48 (8.33%) | 3 / 48 (6.25%) | -1 query |
| **Rank 3 Hits (Answerables)** | 0 / 48 (0.00%) | 1 / 48 (2.08%) | +1 query |
| **Rank 4 Hits (Answerables)** | 0 / 48 (0.00%) | 0 / 48 (0.00%) | 0 |
| **No Hit in Top-4 (Answerables)** | 0 / 48 (0.00%) | **13 / 48 (27.08%)** | +13 queries |
| **Hit Rate@4 (Answerables)** | **100.0%** (48/48) | **72.92%** (35/48) | -27.08% |
| **Precision@4 (Answerables)** | **46.35%** | **23.96%** | -22.39% |
| **Precision@4 (All 60)** | **37.08%** | **19.17%** | -17.91% |

### 2.3 Why 13 Queries Missed Strict Passage Matching
Analysis of the 13 queries that had file hits but missed strict passage matching revealed three causes:
1. **Chunk Boundary Truncation:** The chunking configuration (`chunk_size=800, chunk_overlap=150`) split contiguous sections across chunks. The target substring spanned the boundary.
2. **Lexical Substring Specificity:** The `expected_passages` list in `dataset.json` contains narrow verbatim phrases (e.g., `"AES-256 at rest"`). The retriever returned Chunk 1 of `api_security_standards.md` which discusses API keys and TLS, while the exact AES-256 passage was in Chunk 2.
3. **Document-Level Reranking Bias:** The TinyBERT CrossEncoder scored high on general vocabulary matches across the document rather than the specific sentence containing the exact answer token.

**Auditor Recommendation:** Always disclose that 100% Hit Rate and 0.767 MRR are **document-level retrieval metrics**, whereas strict passage-level Hit Rate is **72.92%** and passage MRR is **0.6840**.

---

## 3. Precision@K and Recall Investigation

### 3.1 Precision@2 vs. Precision@4
The resume cites two precision numbers:
- **Precision@2: 58.33%**
- **Precision@4: 37.08%**

Both metrics originate from the ablation benchmarks in [`RAG_Evaluation_Results/RAG_Benchmark_Results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/RAG_Benchmark_Results.csv):
- **Row 4 (Config 3, $K=2$):** Precision@2 = $0.5833$ (evaluated over all 60 queries).
  - Sum of precision scores = $0.5833 \times 60 = 35.0$.
  - Precision on 48 answerable queries = $\frac{35.0}{48} = \mathbf{72.92\%}$.
- **Row 5 (Config 4, $K=4$):** Precision@4 = $0.3708$ (evaluated over all 60 queries).
  - Sum of precision scores = $0.3708 \times 60 = 22.25$.
  - Precision on 48 answerable queries = $\frac{22.25}{48} = \mathbf{46.35\%}$.

**Mathematical Relationship:**
As $K$ increases from 2 to 4, Precision drops monotonically:
$$\text{Precision@2} = 58.33\% \longrightarrow \text{Precision@4} = 37.08\%$$
This is expected behavior in information retrieval: each document in the corpus contains at most 1–2 truly relevant chunks. When retrieving $K=4$ candidates, the denominator doubles to 4, guaranteeing that Precision@K must decrease unless additional relevant chunks exist.

### 3.2 The Erroneous "Recall: 80%" Definition
In [`RAG_Evaluation_Results/benchmark_runner.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/benchmark_runner.py#L263):
```python
r_at_k = 1.0 if relevant_hits > 0 else 0.0
recalls.append(r_at_k)
```
- For the 48 answerable queries: `relevant_hits > 0` for all 48 queries $\implies r_{\text{at\_k}} = 1.0$.
- For the 12 unanswerable queries: `expected_document is None` $\implies r_{\text{at\_k}} = 0.0$.
- Average across all 60 queries:
  $$\text{Mean Recall} = \frac{48 \times 1.0 + 12 \times 0.0}{60} = \frac{48}{60} = \mathbf{0.8000} \quad (80.0\%)$$

**Auditor Finding:**
This formula does **NOT** measure Information Retrieval Recall (which is $\frac{\text{Relevant Retrieved}}{\text{Total Relevant Existing}}$). It is simply the **binary hit rate across the full 60-query benchmark dataset**, where the 12 unanswerable queries pull the score down to $80\%$.
On the 48 answerable queries, the file-level hit rate is **100%**. Calling $48/60$ "overall recall" is a methodological error.

---

## 4. Summary of Verified Mathematical Truths

| Claim / Metric | Reported | Audit Verification | Mathematical Status |
|---|:---:|:---:|---|
| **MRR (Overall, 60 queries)** | 0.767 | **0.7667** ($46.0 / 60$) | **VERIFIED** (Coarse File-Level) |
| **MRR (Answerable, 48 queries)** | 0.9583 | **0.9583** ($46.0 / 48$) | **VERIFIED** (Coarse File-Level) |
| **MRR (Strict Passage, 48 queries)** | Unreported | **0.6840** ($32.83 / 48$) | **NEW CALCULATION** |
| **MRR (Strict Passage, 60 queries)** | Unreported | **0.5472** ($32.83 / 60$) | **NEW CALCULATION** |
| **Rank-1 Hit Rate (Answerables)** | 83.3% | **91.67%** ($44 / 48$) | **CONTRADICTED** (Math Incompatible) |
| **Rank-1 Hit Rate (Overall)** | Unreported | **73.33%** ($44 / 60$) | **NEW CALCULATION** |
| **Hit Rate@4 (Answerables)** | 100% | **100.0%** ($48 / 48$) | **VERIFIED** (Coarse File-Level) |
| **Hit Rate@4 (Strict Passage)** | Unreported | **72.92%** ($35 / 48$) | **NEW CALCULATION** |
| **Precision@4 (Overall)** | 37.08% | **37.08%** ($22.25 / 60$) | **VERIFIED** (Coarse File-Level) |
| **Precision@4 (Answerables)** | Unreported | **46.35%** ($22.25 / 48$) | **NEW CALCULATION** |
| **Precision@2 (Overall)** | 58.33% | **58.33%** ($35.0 / 60$) | **VERIFIED** (Coarse File-Level) |
| **Precision@2 (Answerables)** | Unreported | **72.92%** ($35.0 / 48$) | **NEW CALCULATION** |
| **Recall@4 (Overall)** | 80.0% | $48 / 60 = 0.80$ | **MISCLASSIFIED** (Binary Hit Rate) |
