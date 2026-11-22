# Independent RAG Evaluation Audit: Dataset Integrity & Corpus Architecture Report

**Audit Date:** November 22, 2026  
**Auditor:** Independent RAG Evaluation Auditor & Senior ML Engineer  
**Dataset Path:** [`data/evaluation/dataset.json`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/evaluation/dataset.json)  
**Vector Database Path:** [`data/chroma/chroma.sqlite3`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/chroma/chroma.sqlite3)  

---

## 1. Evaluation Dataset Taxonomy & Structure

The evaluation dataset was audited across all 60 examples in [`data/evaluation/dataset.json`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/evaluation/dataset.json). Every record adheres to the Pydantic schema [`EvaluationExample`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/app/models/schemas.py#L90-L105).

### 1.1 Complete Dataset Composition

```
========================= Benchmark Dataset Composition =========================
Total Queries:                                   60
  - Answerable Queries (is_insufficient=False):   48 (80.0%)
  - Unanswerable Queries (is_insufficient=True):  12 (20.0%)
Question Taxonomy:
  - Factual Queries (Single Fact / Lookup):      51 (85.0%)
      - Answerable Factual:                      39 (65.0%)
      - Unanswerable Factual (Negative Controls):12 (20.0%)
  - Open-Ended Queries (Synthesis / Summary):      9 (15.0%)
      - Answerable Open-Ended:                    9 (15.0%)
      - Unanswerable Open-Ended:                  0 (0.0%)
Unique Questions:                                60 (Zero Duplicate Strings)
=================================================================================
```

### 1.2 Target Document Distribution (Ground Truth)

For the 48 answerable queries, target document attribution is distributed across the 3 indexed corpus documents:

| Expected Target Document | Total Queries | % of Answerables | % of Full Dataset | Primary Subject Matter |
|---|:---:|:---:|:---:|---|
| [`api_security_standards.md`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/sample_documents/api_security_standards.md) | 24 | 50.0% | 40.0% | JWT, OAuth2, Rate Limiting, TLS, CORS, Cryptography |
| [`acme_platform_architecture.md`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/sample_documents/acme_platform_architecture.md) | 14 | 29.2% | 23.3% | Microservices, Kafka, PostgreSQL, Redis, Kubernetes |
| [`incident_response_playbook.txt`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/sample_documents/incident_response_playbook.txt) | 10 | 20.8% | 16.7% | Severity Levels, On-call rotation, Post-mortems, Escalation |
| **None (Unanswerable Rejection Queries)** | 12 | — | 20.0% | Out-of-domain topics (HR, 401k, Travel, Facilities) |
| **Total Benchmark Suite** | **60** | **100.0%** | **100.0%** | Comprehensive Systems Engineering Corpus |

---

## 2. Indexed Corpus Architecture & Vector Store Footprint

### 2.1 The Underlying Document Corpus
The vector database is stored locally in ChromaDB SQLite format at [`data/chroma/chroma.sqlite3`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/data/chroma/chroma.sqlite3).

A database inspection confirms the exact corpus footprint:
- **Total Indexed Documents:** 3 canonical documents.
- **Chunking Parameters:**
  - `CHUNK_SIZE`: 800 characters
  - `CHUNK_OVERLAP`: 150 characters
  - Chunking strategy: Recursive character text splitter (`["\n\n", "\n", " ", ""]`)
- **Total Chunks Generated and Stored:** Exactly **9 chunks** (3 chunks per document).

### 2.2 Corpus Chunk Breakdown

| Document Name | File Format | Character Count | Chunk Count | Chunk ID Range |
|---|:---:|:---:|:---:|---|
| `acme_platform_architecture.md` | Markdown | ~2,100 chars | 3 chunks | `acme_platform_architecture_chunk_0` .. `_2` |
| `incident_response_playbook.txt` | Plain Text | ~1,950 chars | 3 chunks | `incident_response_playbook_chunk_0` .. `_2` |
| `api_security_standards.md` | Markdown | ~2,300 chars | 3 chunks | `api_security_standards_chunk_0` .. `_2` |
| **Total Active Database** | | **~6,350 chars** | **9 chunks** | Fully indexed in ChromaDB |

---

## 3. Dataset Integrity, Biases, and Methodological Limitations

An independent evaluation engineer must scrutinize the benchmark dataset for validity, leakage, and generalizability:

### 3.1 Retrieval Space Ratio (Triviality of Top-K)
In large-scale production RAG, an index contains millions of chunks, and retrieving $K=4$ evaluates a needle in a massive haystack (retrieval ratio $\approx 10^{-6}$).

In this project:
- Total chunks in database = **9 chunks**.
- Configured retrieval top-$K$ = **4 chunks**.
- **Retrieval Ratio:**
  $$\frac{K}{\text{Total Chunks}} = \frac{4}{9} = \mathbf{44.4\%}$$
- When retrieving top-4 candidates, the retriever retrieves nearly **half of the entire knowledge base**.
- Because each document comprises 3 chunks, retrieving 4 chunks mathematically guarantees that chunks from at least two documents are always present in every single retrieval response!
- This explains why **file-level Hit Rate@4 is 100%**: with 9 total chunks and 3 target chunks per document, finding at least 1 target chunk in the top-4 is statistically very easy for hybrid dense + BM25 search.

### 3.2 Data Leakage and Vocabulary Alignment
Inspection of the questions in `dataset.json` indicates that the benchmark questions were authored directly from the 3 source documents:
- Questions frequently reuse the exact technical terms from the document text (e.g., `"P1 incident response SLA"`, `"JWT asymmetric signing algorithm RS256"`, `"Kafka cluster partition count"`).
- This high degree of lexical alignment artificially benefits both BM25 token matching and cosine similarity in dense retrieval.
- There are no misspellings, colloquialisms, conversational interruptions, or syntactically ambiguous questions in the benchmark.

### 3.3 Multi-Hop Reasoning Deficit
- All 48 answerable questions are **single-document queries**.
- Zero questions require synthesizing facts across two separate documents (e.g., combining API security rate limiting with the incident response escalation path for a DDoS attack).
- While the dataset is well-suited for single-hop factual lookup and document-level attribution, it cannot validate multi-hop graph retrieval or agentic step-by-step query decomposition.

### 3.4 Unanswerable Query Rejection (The 12 Negative Controls)
The inclusion of 12 negative control questions (Q41–Q52) is a commendable practice for RAG safety evaluation:
- Examples: `"What is Acme's 401k employer match policy?"`, `"How many days of paid time off are allocated annually?"`, `"Where is Acme's EMEA physical headquarters located?"`.
- None of these topics exist in the systems architecture documents.
- **The Evaluation Finding:** Because the retriever still returns 4 chunks for these queries, evaluating refusal accuracy tests whether the LLM or post-processor can recognize context irrelevance.
- In [`RAG_Benchmark_Results.csv`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/RAG_Evaluation_Results/RAG_Benchmark_Results.csv), **Refusal Accuracy was only 8.33% (1/12)** when using `DeterministicMockLLM`. The mock LLM matched common English stopwords and extracted random sentences instead of acknowledging insufficient context.

---

## 4. Ground Truth Passage Alignment Audit

The dataset provides two levels of ground truth:
1. `expected_document`: The filename containing the answer.
2. `expected_passages`: A list of 1–3 short string excerpts expected to contain the factual answer.

### 4.1 Strict Passage Matching Audit
When comparing retrieved chunks against `expected_passages`:
- In **35 out of 48 answerable queries (72.92%)**, at least one retrieved chunk contained an exact substring match from `expected_passages`.
- In **13 out of 48 queries (27.08%)**, the retrieved chunks belonged to `expected_document`, but lacked the exact string in `expected_passages`.
- **Root Cause:** In 9 of these 13 cases, the relevant fact was located in a different chunk of the same document (e.g., Chunk 0 vs Chunk 1). In 4 cases, the substring was split across the 150-character boundary overlap.

---

## 5. Summary Scorecard: Dataset Suitability

| Evaluation Dimension | Rating | Technical Assessment |
|---|:---:|---|
| **Syntactic Validity** | **100% (5/5)** | Valid JSON, strict Pydantic compliance, zero missing fields. |
| **Negative Control Design** | **100% (5/5)** | Exactly 20% (12/60) unanswerable queries included to test hallucination/refusal. |
| **Label Quality** | **85% (4/5)** | Clear expected answers and source document tags; passage substrings are slightly brittle. |
| **Corpus Scale Realism** | **30% (1.5/5)** | 3 documents (9 chunks) is a minimal toy corpus; $K=4$ retrieves 44.4% of all chunks. |
| **Query Complexity** | **60% (3/5)** | Strong factual single-hop coverage; zero multi-hop cross-document reasoning. |
| **Overall Dataset Fitness** | **75% (3.75/5)** | **Suitable for functional unit testing and pipeline demonstration; unsuitable as an enterprise-scale retrieval benchmark without scaling the corpus to $\ge 1,000$ documents.** |
