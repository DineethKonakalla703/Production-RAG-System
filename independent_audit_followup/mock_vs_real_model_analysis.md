# Technical Audit: Mock Components vs. Real Production Models & Cross-Encoder Calibration

**Audit Date:** November 22, 2026  
**Auditor:** Independent RAG Evaluation Auditor & Senior ML Engineer  
**Embedding Source:** [`app/services/embeddings.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/embeddings.py)  
**LLM Source:** [`app/services/rag.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/rag.py)  
**Reranker Source:** [`app/services/reranker.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/reranker.py)  

---

## 1. Component Architecture Breakdown: What Was Real vs. What Was Mocked

The repository implements a modular, dual-mode architecture: it supports live commercial cloud providers (OpenAI) while defaulting to local, keyless mock providers for deterministic, offline reproducibility.

```
+---------------------------------------------------------------------------------------------------+
|                                  RAG Execution Pipeline Audit                                     |
+--------------------------+-------------------------------------+----------------------------------+
| Pipeline Component       | Runtime Implementation              | Operational Nature               |
+--------------------------+-------------------------------------+----------------------------------+
| Lexical Retrieval        | BM25Okapi (In-Memory)               | REAL (Deterministic Algorithmic) |
| Dense Vector Database    | ChromaDB SQLite Persistence         | REAL (Embedded Storage Engine)   |
| Dense Embeddings         | DeterministicMockEmbeddings         | MOCK (128-dim SHA-256 Hashing)   |
| Candidate Fusion         | Reciprocal Rank Fusion (RRF, k=60)  | REAL (Algorithmic Rank Fusion)   |
| Neural Reranker          | cross-encoder/ms-marco-TinyBERT     | REAL (PyTorch Neural Model, CPU) |
| Generation Engine (LLM)  | DeterministicMockLLM                | MOCK (Rule-Based Regex Extractor)|
| Telemetry Tracing        | In-Memory Span + JSONL Audit Log    | REAL (Local Structured Tracing)  |
+--------------------------+-------------------------------------+----------------------------------+
```

---

## 2. Deep Dive: The Mock Implementations

### 2.1 `DeterministicMockEmbeddings` ([`app/services/embeddings.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/embeddings.py#L11-L54))
- **Dimensionality:** 128 dimensions (`dim=128`).
- **Algorithm:**
  - Tokenizes input into words: `re.findall(r"\w+", text.lower())`.
  - For each word, hashes token with SHA-256 to assign a feature bucket (`idx = hash % 128`) and pseudo-random sign (+1.0 or -1.0).
  - Computes character 3-grams (`tri = cleaned[i : i+3]`) to provide sub-word similarity for typos and morphology.
  - Normalizes the resulting vector using L2-norm:
    $$\vec{v}_{\text{norm}} = \frac{\vec{v}}{\|\vec{v}\|_2}$$
- **Characteristics:** Zero network calls, completely offline, zero API cost, preserves basic lexical and n-gram cosine similarities. However, it lacks deep transformer-based semantic understanding (e.g., synonyms like "doctor" and "physician" will have minimal cosine similarity unless character 3-grams overlap).

### 2.2 `DeterministicMockLLM` ([`app/services/rag.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/rag.py#L45-L122))
- **Algorithm:**
  - Extracts the question and the context blocks from prompt messages.
  - Strips stopwords (`"what", "is", "the", "in", "to", "for"`, etc.) from the query.
  - Parses structured context blocks: `[Source 1]: filename\ncontent`.
  - Counts content-token matches per sentence.
  - Sorts matching sentences by score and extracts the top-3 sentences verbatim.
  - Formats the answer with source references:
    ```
    "Based on the provided documents: [Source 1] <Extracted Sentence 1> [Source 2] <Extracted Sentence 2>"
    ```
  - If no sentences match, returns:
    ```
    "I do not have sufficient information in the provided context to answer this question."
    ```
- **Generation Latency:** Sub-millisecond ($0.25$ to $0.51$ ms).
- **Impact on Evaluation:** As demonstrated in the RAGAS audit, because this LLM copies sentences verbatim from retrieved passages, lexical faithfulness evaluation is artificially guaranteed to score near 100%.

---

## 3. The Real Neural Model: Cross-Encoder Reranker

Unlike the embeddings and LLM, the **Cross-Encoder Reranker is a genuine, local PyTorch deep learning model**.

### 3.1 Model Architecture
- **Model Name:** `cross-encoder/ms-marco-TinyBERT-L-2-v2` (from the `sentence-transformers` library).
- **Weights:** 41 PyTorch tensor parameters loaded locally on CPU.
- **Inference Mode:**
  - Evaluates candidate pairs: `pairs = [[query, chunk.content] for chunk in candidates]`.
  - Computes cross-attention transformer embeddings across the concatenated query-document text: `[CLS] query [SEP] passage [SEP]`.
  - Produces real-valued uncalibrated logits $s \in (-\infty, +\infty)$.

### 3.2 Sigmoid Transformation & Calibration Analysis
In [`app/services/reranker.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/services/reranker.py#L84):
```python
norm_s = round(1.0 / (1.0 + 2.71828 ** (-float(s))), 4)
chunk.score = norm_s
```
**Investigative Finding: Calibrated Probability vs. Monotonic Ranking Score:**
1. The codebase applies the standard logistic sigmoid function:
   $$\sigma(s) = \frac{1}{1 + e^{-s}}$$
2. **Monotonicity:** The sigmoid function is strictly monotonically increasing. It maps $(-\infty, +\infty) \to (0, 1)$ while strictly preserving the relative rank ordering of all candidate chunks.
3. **Probability Calibration:**
   - In statistical machine learning, a score $P \in [0, 1]$ is a **calibrated posterior probability** if, among all query-document pairs assigned a score of $0.80$, exactly $80\%$ are genuinely relevant.
   - The MS MARCO TinyBERT model was trained with binary cross-entropy on top-1000 candidate triples for ranking loss, not calibration.
   - Without post-hoc calibration techniques (such as Platt scaling, isotonic regression, or temperature scaling evaluated against validation Brier scores), **these scores are normalized ranking scores, NOT calibrated probabilities of relevance**.
4. **Auditor Recommendation:** Describe reranker scores in technical documentation and interviews as **"sigmoid-normalized cross-attention relevance scores"**, rather than "calibrated posterior probabilities".

---

## 4. Latency Dissection: Mock vs. Real Model Projections

The reported benchmark metrics in [`RAG_Benchmark_Results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/RAG_Benchmark_Results.csv) reflect the hybrid nature of the architecture:

```
+----------------------------------------------------------------------------------------------------+
|                             Empirical Benchmark Latency Dissection                                 |
+--------------------------+---------------------+---------------------+-----------------------------+
| Configuration            | Mean Retrieval (ms) | Mean Gen (LLM) (ms) | Total Mean Latency (ms)     |
+--------------------------+---------------------+---------------------+-----------------------------+
| 1. Pure Dense (K=4)      | 4.97 ms             | 0.25 ms             | 5.23 ms                     |
| 2. Hybrid BM25 (K=4)     | 5.89 ms             | 0.25 ms             | 6.16 ms                     |
| 3. Full Pipeline (K=2)   | 41.77 ms            | 0.30 ms             | 42.13 ms                    |
| 4. Full Pipeline (K=4)   | 29.89 ms            | 0.32 ms             | 30.26 ms (P95: 34.38 ms)    |
| 5. Full Pipeline (K=8)   | 30.30 ms            | 0.51 ms             | 30.86 ms                    |
+--------------------------+---------------------+---------------------+-----------------------------+
```

### 4.1 Observations on Measured Latency
1. **Retrieval without Reranking:** Pure dense and BM25 hybrid search execute in **~5–6 ms**, leveraging fast in-memory SQLite and Python collections.
2. **Neural Reranking Overhead:** Enabling `use_reranker=True` introduces an additional **~24–35 ms** of CPU inference latency. This matches the computational cost of TinyBERT evaluating 8 pairs on modern CPU cores.
3. **Generation Latency:** Generation consistently clocks in at **0.25–0.51 ms** (250–510 microseconds), confirming that no remote LLM network call took place.

### 4.2 Projected Latency with Real Hosted Models (OpenAI)
If the system is switched to `LLM_PROVIDER=openai` and `EMBEDDING_PROVIDER=openai`:

| Pipeline Stage | Current Local Benchmark | Projected Real Model (`text-embedding-3-small` + `gpt-4o-mini`) |
|---|:---:|:---:|
| **Embedding Generation** | ~0.5 ms (SHA-256 local hash) | **~60–120 ms** (HTTPS TLS handshake + OpenAI API) |
| **Vector Search (ChromaDB)** | ~4.5 ms | ~4.5 ms |
| **BM25 Search** | ~1.0 ms | ~1.0 ms |
| **Cross-Encoder Rerank** | ~24.0 ms (Local TinyBERT) | ~24.0 ms (or ~150 ms if using Cohere Rerank API) |
| **LLM Generation** | **0.32 ms** (Mock regex extractor) | **~600–1,500 ms** (OpenAI `gpt-4o-mini` TTFT + token output) |
| **End-to-End Latency** | **30.26 ms** | **~700–1,650 ms** |

**Auditor Conclusion:**
Claiming a **"30.26 ms mean latency"** on a resume without stating that it measures **local retrieval + neural reranking with a mock LLM** is misleading. An interviewer will assume this is end-to-end latency with an actual generative LLM, which is physically impossible given speed-of-light network latencies to OpenAI or Anthropic servers.
