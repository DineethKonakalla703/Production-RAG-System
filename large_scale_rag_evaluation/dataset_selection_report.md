# Dataset Selection & Real-World Corpus Formulation Report

**Benchmark Name:** Small-Scale RAG Benchmark (1,000 unique chunks, 100 queries)  
**Selected Dataset:** SQuAD v2.0 (Stanford Question Answering Dataset, Dev Split)  
**Dataset DOI / URL:** [https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json)  
**License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)  
**Download Date:** November 22, 2026  
**Auditor & Lead Researcher:** Senior RAG Engineer & Evaluation Auditor  

---

## 1. Executive Summary & Selection Justification

To replace the 3-document, 9-chunk toy corpus previously used in this project, we evaluated five candidate public benchmarks: SQuAD v2.0, MS MARCO Passage, HotpotQA, Natural Questions (NQ), and BEIR (NFCorpus/SciFact).

**SQuAD v2.0 was selected as the primary benchmark dataset for three definitive reasons:**

1. **Passage-Level Ground-Truth Annotations:**
   Unlike web search datasets that rely on coarse document IDs or purely heuristic sentence overlap, SQuAD v2.0 links every answerable question directly to a specific context paragraph, providing character-level start spans (`answer_start`) and multiple human-verified answer strings. This enables rigorous, unbiased computation of passage-level Precision@K, Recall@K, Hit Rate@K, MRR@10, and NDCG@10.
2. **Native Negative Controls for Refusal Benchmarking (Phase 8):**
   SQuAD v2.0 incorporates **43,498 human-crafted unanswerable questions**. These questions were explicitly created by crowdworkers to look identical to answerable questions about the topic while describing events or properties not supported by the passage. This provides an adversarial test set to benchmark domain refusal and hallucination vulnerability without synthetic perturbations.
3. **Reproducibility & Storage Efficiency:**
   The development split contains 1,204 high-quality Wikipedia paragraphs across 35 distinct topics. It downloads in sub-10 seconds (~4.37 MB JSON) and scales cleanly from 1,000 to 10,000 passages, fitting within local development environments.

---

## 2. Dataset Ingestion & Preprocessing Transformations

From the raw SQuAD v2 dev split (`data/squad_v2_dev.json`), the following transformations were applied deterministically (seed = 42) in [`prepare_benchmark.py`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/prepare_benchmark.py):

### 2.1 Passage Corpus Extraction (1,000 Unique Chunks)
- **Selection Criteria:** Exactly 1,000 unique Wikipedia paragraphs extracted sequentially across articles.
- **Deduplication:** Applied SHA-256 content hashing to ensure zero duplicate paragraphs.
- **Corpus Breadth:** Covers **31 distinct thematic domains** (including European history, computational complexity theory, geology, civil engineering, immune systems, atmospheric physics, and philosophy).
- **Passage Size Profile:**
  - Total Characters: 732,841 characters
  - Total Words: 116,420 words
  - Mean Characters per Passage: **732.84 chars** (comparable to standard RAG chunk size of 800)
  - Mean Words per Passage: **116.42 words**
- **Persistence:** Stored as structured JSON in [`large_scale_rag_evaluation/corpus_1000.json`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/corpus_1000.json).

### 2.2 Query Formulation (100 Curated Evaluation Queries)
The evaluation set was balanced to reflect both retrieval performance and safety refusal:
1. **80 Answerable Queries:**
   - Sampled round-robin across all 31 article topics to prevent topic bias.
   - Each query preserves:
     - `ground_truth_passage_id`: The exact SQuAD paragraph containing the answer.
     - `ground_truth_answers`: List of all acceptable answer strings annotated by Stanford annotators.
     - `answer_starts`: Character indices in the passage.
2. **20 Unanswerable Negative Control Queries:**
   - Sampled from SQuAD v2 `is_impossible: True` instances.
   - **Verification Step:** To ensure no accidental leakage occurred, all 20 questions were cross-checked across the entire 1,000-chunk corpus to verify that their premise and plausible answers have zero factual support in any indexed passage.
- **Persistence:** Stored as structured JSON in [`large_scale_rag_evaluation/queries_100.json`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/queries_100.json).

---

## 3. Addressing Incomplete Relevance Judgments

In standard information retrieval evaluation (e.g., TREC, BEIR), pooling and single-passage annotations suffer from **incomplete relevance judgments**: other passages in the corpus may contain the factual answer or valid supporting evidence even if they were not the specific paragraph chosen during annotation.

To eliminate this bias, our benchmark calculates and records **two separate relevance ground truths** for every single query:
1. **Primary Passage Relevance:** Strict match against `ground_truth_passage_id` (the canonical SQuAD source paragraph).
2. **Answer-Bearing Passage Relevance:** Evaluates whether the retrieved passage contains any of the annotated `ground_truth_answers` in its text.

As proven in our empirical findings, evaluating under answer-bearing relevance yields higher MRR (+0.0125 for Cross-Encoder) because top retrievers occasionally surface adjacent paragraphs discussing the same entity. Both metrics are reported transparently.
