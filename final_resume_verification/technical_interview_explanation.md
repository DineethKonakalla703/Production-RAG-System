# Technical Interview Deep-Dive Guide: Production RAG System

**Author:** Senior RAG Engineer & Independent Resume Verification Auditor  
**Document Purpose:** Complete technical interview preparation covering architectural design decisions, empirical trade-offs, and statistical defense.  

---

## 1. The 90-Second System Walkthrough

> *"In this project, I built and evaluated an enterprise-pattern production RAG system combining lexical and dense search with cross-attention reranking.  
> The backend is built with FastAPI and ChromaDB, implementing an in-memory BM25 index and a local PyTorch neural pipeline using `all-MiniLM-L6-v2` for 384-dimensional dense embeddings and `ms-marco-TinyBERT` for cross-encoder reranking.  
> To test retrieval performance rigorously, I benchmarked 5 distinct retrieval architectures across 1,000 unique Wikipedia passages and 100 SQuAD v2.0 queries, including 20 adversarial negative controls.  
> The benchmark demonstrated that while BM25 is very fast (3.15 ms) and pure dense retrieval struggles with exact keyword entities (62.5% P@1), fusing the two using Reciprocal Rank Fusion ($k=60$) brings Hit@5 to 97.5%.  
> Adding a cross-encoder reranker further concentrates relevant evidence at the top, achieving an **85.0% Rank-1 Precision**, **0.914 MRR@10**, and **0.933 NDCG@10**—a statistically significant **+22.1% relative improvement** over dense retrieval ($p = 5.15 \times 10^{-5}$, paired Wilcoxon test). The hybrid retrieval stage executes in **22.7 ms**, and the cross-encoder adds ~86 ms of CPU forward-pass compute."*

---

## 2. Core Interview Questions & Model Answers

### Q1: "Walk me through your retrieval pipeline. What happens from user query to reranked output?"
**Answer:**
1. **Query Ingestion & Validation:** The user query arrives at the FastAPI `/query` endpoint, where it is validated via Pydantic v2 schemas and sanitized.
2. **Dual-Stream Retrieval:**
   - **Lexical Branch:** The query is tokenized, stripped of punctuation, and queried against an in-memory `BM25Okapi` inverted index, returning the top-20 passages ranked by BM25 IDF scores.
   - **Dense Branch:** The query is encoded into a 384-dimensional normalized vector via `all-MiniLM-L6-v2` and queried against ChromaDB's persistent HNSW index, returning the top-20 passages ranked by cosine similarity.
3. **Candidate Fusion (RRF):** The two candidate lists are merged using Reciprocal Rank Fusion:
   $$\text{RRF Score}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{60 + r_m(d)}$$
   The top-20 fused candidates are selected.
4. **Cross-Encoder Neural Reranking:** The top-20 pairs `(query, passage_content)` are fed into `ms-marco-TinyBERT-L-2-v2`. The model computes full cross-attention across all tokens and outputs real-valued logits, which are normalized using the logistic sigmoid function $\sigma(s) = \frac{1}{1 + e^{-s}}$. The candidates are sorted in descending order of score.
5. **Context Tagging & Citation Extraction:** The top-$K$ passages (default $K=4$ or $K=5$) are formatted with untrusted boundary tags, and citation markers (`[Source 1]`, `[Source 2]`) are extracted.
6. **Telemetry Logging:** Latencies for retrieval, reranking, and formatting are measured with `time.perf_counter()` and appended to `query_audit.jsonl`.

---

### Q2: "Why did pure BM25 outperform pure Dense retrieval on your benchmark (MRR 0.850 vs. 0.748)?"
**Answer:**
- "This was one of the most interesting empirical findings of the benchmark. SQuAD v2.0 questions were written by human crowdworkers while reading Wikipedia paragraphs. As a result, questions frequently contain exact proper nouns, dates, and specialized terminology (e.g., '1066', 'William the Conqueror', 'Normandy').
- BM25 explicitly computes Inverse Document Frequency (IDF) on exact word tokens: when a rare named entity appears in both the question and the passage, BM25 assigns it immense weight, making retrieval nearly instantaneous and highly accurate.
- Dense bi-encoder embeddings (`all-MiniLM-L6-v2`) project text into a fixed 384-dimensional continuous space. While they excel at broad topical semantic similarity and paraphrasing, they can dilute exact alphanumeric matches if the overall passage context is semantically broad.
- This is exactly why production RAG requires **hybrid fusion**: BM25 catches exact keyword entities, while dense embeddings catch semantic paraphrasing."

---

### Q3: "How does Reciprocal Rank Fusion (RRF) work, and why did you choose it over linear combination?"
**Answer:**
- "Linear combination requires normalizing scores from two fundamentally incompatible scales: BM25 produces unbounded positive real scores $[0, +\infty)$ dependent on passage length, whereas cosine similarity produces bounded values $[-1, 1]$. Min-max normalization of BM25 can be volatile across queries of varying token length.
- Reciprocal Rank Fusion bypasses score scale disparities by combining rank positions rather than raw scores:
  $$\text{RRF Score}(d) = \frac{1}{60 + r_{\text{bm25}}(d)} + \frac{1}{60 + r_{\text{dense}}(d)}$$
- With the standard constant $k=60$:
  - A passage ranked #1 in either system receives an initial boost of $\frac{1}{61} \approx 0.0164$.
  - A passage ranked in the top-5 by *both* systems accumulates score from both sides and rises above passages favored by only one retriever.
  - It is parameter-free, computationally negligible ($<0.05$ ms), and monotonic."

---

### Q4: "What is the difference between a Bi-Encoder and a Cross-Encoder, and why use both?"
**Answer:**
- **Bi-Encoder (ChromaDB + `all-MiniLM-L6-v2`):** Encodes the query and passages *independently* into dense vectors. The similarity is computed via dot product or cosine distance. Because passage vectors can be precomputed and indexed into an HNSW graph, search over 1,000 chunks takes only ~2 ms. However, because tokens do not interact during encoding, fine-grained cross-token nuances are lost.
- **Cross-Encoder (`ms-marco-TinyBERT`):** Concatenates the query and passage together: $[CLS] q [SEP] p [SEP]$ and passes them through a transformer. Every token in the query attends to every token in the passage via self-attention.
- **Why Both:** Running a cross-encoder across thousands of passages is computationally prohibitive ($O(N \cdot L^2)$). By using the bi-encoder + BM25 to prune the search space to the top-20 candidates, we only run the cross-encoder on 20 pairs, achieving the accuracy of full cross-attention in ~86 ms of CPU inference."

---

### Q5: "How did you prove that your results were statistically significant?"
**Answer:**
- "I conducted paired hypothesis testing on the 80 answerable queries comparing Config E (Cross-Encoder) against Config B (Dense Retrieval):
  1. **Two-Tailed Wilcoxon Signed-Rank Test:** Because information retrieval metrics (like reciprocal ranks) are bounded and non-normally distributed, parametric t-tests are invalid. The Wilcoxon test yielded $W = 177.0$ and a $p$-value of **$5.15 \times 10^{-5}$** ($p < 0.001$).
  2. **Bootstrap 95% Confidence Intervals:** I resampled the paired differences with replacement over $B = 2,000$ iterations. The 95% confidence interval for the MRR@10 gain was **$[+0.0980, +0.2348]$**.
- Because the interval strictly excludes zero, we can state with 95% mathematical confidence that the cross-encoder delivers a genuine performance improvement of at least $+0.098$ MRR points over dense retrieval."

---

### Q6: "What happened when you tested the 20 unanswerable questions (negative controls)?"
**Answer:**
- "SQuAD v2 unanswerable questions were adversarially designed to be about the topic of the text without having an answer in the passage.
- When evaluating retrieval scores:
  - Mean Top-1 Dense similarity on answerables was **0.597** vs. **0.572** on unanswerables (only a 4.1% difference).
  - Mean Top-1 Cross-Encoder score on answerables was **0.734** vs. **0.662** on unanswerables (only a 9.7% difference).
- **The Core Lesson:** Similarity thresholds in vector databases cannot reliably detect unanswerable queries. Retrievers retrieve topically related passages; they do not perform formal logic or entailment verification. Refusal behavior must be handled downstream by an NLI classifier or an LLM self-verification reading prompt."
