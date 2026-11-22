# Benchmark Reproduction & Execution Runbook

**Benchmark Name:** Small-Scale Production RAG Evaluation (1,000 Chunks, 100 Queries)  
**Location:** [`large_scale_rag_evaluation/`](file:///d:/dineth%20lakshmi/Documents/projects_/rag_system_for_evaluation/large_scale_rag_evaluation/)  
**Prerequisites:** Python 3.12+, PyTorch 2.1+, ChromaDB, Sentence-Transformers, Rank-BM25, Scipy, Matplotlib  

---

## 1. Environment & Offline Setup

Ensure offline deterministic mode is enabled so Hugging Face models are loaded from the local cache:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
```

---

## 2. Step-by-Step Execution Sequence

### Step 1: Prepare Corpus & Evaluation Dataset
Extracts exactly 1,000 unique Wikipedia paragraphs from SQuAD v2 dev split and balances 100 evaluation queries (80 answerable, 20 unanswerable negative controls):

```powershell
.\.venv\Scripts\python.exe large_scale_rag_evaluation/prepare_benchmark.py
```
*Outputs:*
- `corpus_1000.json` (1,000 passages)
- `queries_100.json` (100 queries)
- `dataset_manifest.json` (audit checksums and counts)

---

### Step 2: Index Corpus & Profile Hardware Ingestion
Generates 384-dimensional dense embeddings using `all-MiniLM-L6-v2`, builds the persistent ChromaDB collection (`squad_small_1000`), and builds the serialized `BM25Okapi` index:

```powershell
.\.venv\Scripts\python.exe large_scale_rag_evaluation/index_benchmark.py
```
*Outputs:*
- `data/embeddings_1000.npy` (precomputed embeddings matrix)
- `chroma_db/` (ChromaDB SQLite and HNSW persistent vector store)
- `data/bm25_1000.pkl` (serialized BM25 index)
- `ingestion_statistics.csv` (embedding time, throughput, RAM, disk usage)

---

### Step 3: Run Multi-Configuration Retrieval Benchmark
Executes all 5 retrieval strategies (BM25, Dense, Linear Hybrid, Hybrid RRF, and Hybrid RRF + Cross-Encoder) across the 100 queries:

```powershell
.\.venv\Scripts\python.exe large_scale_rag_evaluation/run_retrieval_benchmark.py
```
*Outputs:*
- `retrieval_benchmark_results.csv` (5-way comparison table of P@K, Recall@K, Hit@K, MRR@10, NDCG@10, MAP@10)
- `per_query_metrics.csv` (500-row detailed per-query evaluation data)
- `latency_and_scalability.csv` (cold-start vs. warm Mean, P50, P90, P95, P99 latency percentiles)

---

### Step 4: Generate Statistical Analysis & Publication Graphs
Computes paired Wilcoxon signed-rank tests, bootstrap 95% confidence intervals, and renders all 10 high-resolution charts:

```powershell
.\.venv\Scripts\python.exe large_scale_rag_evaluation/analyze_and_visualize.py
```
*Outputs:*
- `statistical_analysis.md` (paired hypothesis test results and $p$-values)
- `graphs/01_precision_at_k.png` through `graphs/10_ablation_radar_summary.png`

---

## 3. Directory File Verification Checklist

```
large_scale_rag_evaluation/
├── data/
│   ├── squad_v2_dev.json                  # Downloaded raw SQuAD v2 dev split
│   ├── embeddings_1000.npy                # Cached 1000x384 embedding array
│   └── bm25_1000.pkl                      # Serialized BM25 index
├── chroma_db/                             # ChromaDB persistent storage
│   └── chroma.sqlite3                     # SQLite database file (12.56 MB)
├── graphs/                                # Publication-ready 300-DPI charts (10 figures)
│   ├── 01_precision_at_k.png
│   ├── 02_recall_at_k.png
│   ├── 03_mrr_and_map_comparison.png
│   ├── 04_ndcg_at_10_comparison.png
│   ├── 05_latency_by_configuration.png
│   ├── 06_latency_percentiles_cold_vs_warm.png
│   ├── 07_indexing_throughput_and_resource.png
│   ├── 08_incomplete_relevance_impact.png
│   ├── 09_refusal_and_answerability_curve.png
│   └── 10_ablation_radar_summary.png
├── prepare_benchmark.py                   # Corpus & query extraction script
├── index_benchmark.py                     # Neural embedding & indexing script
├── run_retrieval_benchmark.py             # 5-way ablation execution script
├── analyze_and_visualize.py               # Statistical tests & graph generator
├── corpus_1000.json                       # 1,000 unique passages
├── queries_100.json                       # 100 curated evaluation queries
├── dataset_manifest.json                  # Source manifest & checksums
├── ingestion_statistics.csv               # Profiling table for embedding & indexing
├── retrieval_benchmark_results.csv        # Comprehensive 5-way metrics summary
├── per_query_metrics.csv                  # 500 query-level evaluation records
├── latency_and_scalability.csv            # Detailed latency percentiles
├── statistical_analysis.md                # Paired Wilcoxon & Bootstrap CI report
├── dataset_selection_report.md            # Dataset selection rationale
├── benchmark_comparison.md                # Multi-configuration comparison narrative
├── limitations_and_threats_to_validity.md # Methodological boundaries & threats
├── corrected_resume_metrics.md            # Audit-proof resume metrics & bullets
├── technical_interview_explanation.md     # Q&A guide for interviews
└── benchmark_reproduction_guide.md        # This runbook
```
