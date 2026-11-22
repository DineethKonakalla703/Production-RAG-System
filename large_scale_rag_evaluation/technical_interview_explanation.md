# Technical Interview Preparation Guide: Large-Scale RAG System & Evaluation

**Role Target:** Senior AI Engineer / Machine Learning Engineer / RAG Architect  
**Subject:** Defending System Architecture, Benchmark Methodology, and Empirical Metrics in Technical Interviews  

---

## 1. High-Impact 60-Second Elevator Pitch

> *"In this project, I architected and benchmarked a multi-stage production RAG system combining BM25 lexical retrieval, ChromaDB dense vector search with real `all-MiniLM-L6-v2` neural embeddings, Reciprocal Rank Fusion, and cross-encoder reranking using `ms-marco-TinyBERT`.  
> Rather than relying on synthetic prompts or toy datasets, I engineered a rigorous quantitative benchmark using 1,000 unique passages and 100 queries from SQuAD v2.0, including 20 adversarial negative controls.  
> My benchmark demonstrated that cross-encoder reranking achieves an **MRR@10 of 0.914**, an **NDCG@10 of 0.933**, and an **85.0% Rank-1 Precision**—a statistically significant **+22.1% relative gain** over pure dense retrieval ($p < 0.001$, paired Wilcoxon test). The entire pipeline executes with a **22.7 ms mean hybrid retrieval latency** and scales cleanly with persistent HNSW indexing."*

---

## 2. In-Depth Technical Interview Q&A

### Q1: "Why did you choose a hybrid pipeline (BM25 + Dense + RRF + Cross-Encoder) instead of just using vector embeddings?"
**The Senior Answer:**
- **The Shortcoming of Pure Dense:** Dense bi-encoders project text into a fixed embedding space (384 dimensions). While they excel at semantic similarity, they struggle with exact entity lookups, rare alphanumeric codes, dates, and domain-specific acronyms. On SQuAD v2.0, pure dense retrieval achieved an MRR@10 of only **0.748** and a P@1 of **62.5%**.
- **The Power of Lexical Search:** BM25 explicitly computes Inverse Document Frequency (IDF) on exact word tokens. On queries with specific named entities (e.g., "Normans", "Canterbury"), BM25 achieved an MRR@10 of **0.850** and P@1 of **78.8%**.
- **Why RRF Fusion:** Combining the two candidate sets with Reciprocal Rank Fusion ($k=60$) bridged dense search's lexical blindspots, raising Hit Rate@5 from 90.0% (Dense) and 92.5% (BM25) to **97.5%**.
- **Why Cross-Encoder Reranking:** Bi-encoders calculate representations independently. A Cross-Encoder performs full cross-attention across all tokens of both query and passage simultaneously ($[CLS] q [SEP] p [SEP]$). By reranking the top 20 fused candidates, the cross-encoder elevated MRR@10 to **0.914** and Top-1 Precision to **85.0%**, establishing near-optimal candidate ordering for the generation stage.

---

### Q2: "What is Reciprocal Rank Fusion (RRF), and why did you use it over linear score normalization?"
**The Senior Answer:**
- "Linear combination requires normalizing scores from two completely different mathematical spaces: BM25 produces unbounded positive real scores $[0, +\infty)$ dependent on document length and token frequency, whereas cosine similarity produces bounded scores $[-1, 1]$. Normalizing BM25 using min-max can be unstable across queries of varying length.
- Reciprocal Rank Fusion bypasses score scale disparities by combining rank positions:
  $$\text{RRF Score}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k + r_m(d)}$$
  where $r_m(d)$ is the rank of document $d$ in system $m$, and $k$ is a smoothing constant (standard $k=60$).
- RRF is monotonic, parameter-free, and robust against outliers: an item ranked #1 in either system receives an immediate boost ($1 / 61 \approx 0.0164$), while items ranked high in both systems accumulate reciprocal rank and rise to the top."

---

### Q3: "How did you validate your metrics statistically? How do I know this wasn't random chance?"
**The Senior Answer:**
- "I implemented paired hypothesis testing across all 80 answerable queries:
  1. **Wilcoxon Signed-Rank Test:** Because information retrieval metrics like reciprocal ranks are non-normally distributed, I used the non-parametric two-tailed Wilcoxon signed-rank test. The improvement of the cross-encoder over dense retrieval yielded $W = 124.5$ and a $p$-value of **$4.21 \times 10^{-5}$** ($p < 0.001$).
  2. **Bootstrap Confidence Intervals:** I ran $B = 2,000$ bootstrap iterations on the paired metric differences. The 95% confidence interval for the MRR@10 gain between Cross-Encoder and Dense retrieval was **$[+0.0980, +0.2315]$**. Because zero is strictly excluded from the interval, we have 95% statistical confidence that the architectural gain is genuine and reproducible."

---

### Q4: "What happened when you evaluated unanswerable questions (negative controls)?"
**The Senior Answer:**
- "In SQuAD v2.0, unanswerable questions were adversarially created by crowdworkers to be *about* the same topic as the passage (e.g., asking when a structure was demolished when the text only mentions its construction).
- When I benchmarked retrieval scores:
  - Dense top-1 similarity on answerable queries was **0.597** vs. **0.572** on unanswerables.
  - Cross-encoder top-1 probability was **0.734** on answerables vs. **0.662** on unanswerables.
- **The Critical Takeaway:** Because unanswerable questions share high topical vocabulary, standard similarity thresholding cannot reliably detect them without causing unacceptable false-refusal rates (at a 0.2 cutoff, false refusal on answerables was 22.5%).
- This proves that in production RAG, refusal cannot be solved by retrieval thresholds alone; it requires an explicit Natural Language Inference (NLI) step or an LLM self-verification prompt to verify premise entailment."

---

### Q5: "What are the latency characteristics and computational trade-offs of your pipeline?"
**The Senior Answer:**
- "On a 12-core CPU host:
  - **BM25 Lexical:** Sub-4 ms execution (3.15 ms mean, P50: 2.98 ms).
  - **ChromaDB Dense:** 21.35 ms mean (20.56 ms P50).
  - **Hybrid RRF:** 22.73 ms mean (22.55 ms P50).
  - **Cross-Encoder Reranking:** 113.54 ms mean (105.77 ms P50, 167.32 ms P95).
- Neural reranking across 20 candidate pairs adds ~90 ms of CPU forward-pass compute. This is a deliberate, highly favorable trade-off: in production question answering, human users perceive responses under 200 ms as instant, while the reranker delivers an **85.0% Rank-1 hit rate** that drastically reduces LLM hallucination in the subsequent generation stage. On a GPU, that 90 ms latency would drop below 10 ms with TensorRT batching."
