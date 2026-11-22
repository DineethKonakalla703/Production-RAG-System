"""Automated Quantitative RAG Benchmarking Runner.

Executes controlled empirical benchmarks across retrieval strategies (Dense, Hybrid, Reranked)
and top-K values. Computes Precision@K, Recall@K, MRR, NDCG@K, RAGAS metrics,
latency percentiles (Mean, P50, P90, P95), throughput, and hallucination rates.
Outputs:
- RAG_Benchmark_Results.csv
- Comparison PNG charts (retrieval, latency, RAGAS, ablation)
"""

import sys
import os
import json
import time
import math
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure offline operation for reproducibility
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import matplotlib.pyplot as plt

from app.config import get_settings
from app.models.schemas import (
    EvaluationExample,
    RetrievedChunk,
    SourceCitation,
    QueryTiming,
)
from app.services.vector_store import get_vector_store_manager
from app.services.ingestion import ingest_document_content
from app.services.retrieval import retrieve_relevant_chunks
from app.services.rag import (
    get_llm_model,
    format_context_prompt,
    extract_citations,
    is_insufficient_context_answer,
    SYSTEM_PROMPT,
)
from app.services.ragas_eval import (
    calculate_ragas_faithfulness,
    calculate_ragas_answer_relevance,
    calculate_ragas_context_precision,
    calculate_ragas_context_recall,
)
from app.services.evaluation import (
    compute_exact_match,
    compute_llm_as_judge,
    calculate_groundedness,
    calculate_relevance,
    verify_citation_correctness,
    normalize_text_for_match,
)


def ensure_corpus_indexed():
    """Verify that sample corpus is indexed."""
    store = get_vector_store_manager()
    if store.count_chunks() < 9:
        print("[SETUP] Indexing baseline documents...")
        files = [
            PROJECT_ROOT / "data/sample_documents/acme_platform_architecture.md",
            PROJECT_ROOT / "data/sample_documents/incident_response_playbook.txt",
            PROJECT_ROOT / "data/sample_documents/api_security_standards.md",
        ]
        for f in files:
            if f.exists():
                with open(f, "rb") as fp:
                    content = fp.read()
                ingest_document_content(content, f.name)


def calculate_ndcg_at_k(
    retrieved_chunks: List[RetrievedChunk],
    expected_document: Optional[str],
    expected_passages: List[str],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at K (NDCG@K)."""
    if not expected_document:
        return 1.0 if not retrieved_chunks else 0.0

    if not retrieved_chunks:
        return 0.0

    relevance_scores = []
    for chunk in retrieved_chunks[:k]:
        is_hit = (chunk.filename == expected_document) or any(
            p.lower() in chunk.content.lower() for p in expected_passages
        )
        relevance_scores.append(1.0 if is_hit else 0.0)

    # Compute DCG
    dcg = 0.0
    for i, rel in enumerate(relevance_scores):
        dcg += rel / math.log2(i + 2)  # i+2 because rank starts at 1, log2(rank + 1)

    # Compute Ideal DCG (IDCG) - assume at least 1 or 2 relevant chunks exist
    num_relevant_possible = min(k, 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(num_relevant_possible))

    if idcg == 0.0:
        return 0.0
    return round(min(1.0, dcg / idcg), 4)


def execute_custom_pipeline(
    question: str,
    top_k: int,
    use_hybrid: bool,
    use_reranker: bool,
    score_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Execute RAG pipeline with explicit ablation toggles and precise timing."""
    t0 = time.perf_counter()
    retrieved_chunks, retrieval_ms = retrieve_relevant_chunks(
        question=question,
        top_k=top_k,
        score_threshold=score_threshold,
        use_hybrid=use_hybrid,
        use_reranker=use_reranker,
    )

    t_gen_start = time.perf_counter()
    if not retrieved_chunks:
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "answer": "I do not have sufficient information in the provided context to answer this question.",
            "insufficient_context": True,
            "citations": [],
            "retrieved_chunks": [],
            "retrieval_ms": retrieval_ms,
            "generation_ms": 0.0,
            "total_ms": total_ms,
            "error": None,
        }

    context_str = format_context_prompt(retrieved_chunks)
    user_prompt = f"{context_str}\n\nQuestion: {question}\nAnswer:"

    llm = get_llm_model()
    from langchain_core.messages import SystemMessage, HumanMessage

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    try:
        if hasattr(llm, "invoke"):
            result = llm.invoke(messages)
            raw_answer = result.content if hasattr(result, "content") else str(result)
        else:
            raw_answer = str(llm(messages))
        err = None
    except Exception as e:
        raw_answer = "Error during generation"
        err = str(e)

    t_end = time.perf_counter()
    gen_ms = (t_end - t_gen_start) * 1000.0
    total_ms = (t_end - t0) * 1000.0

    insufficient = is_insufficient_context_answer(raw_answer, retrieved_chunks)
    citations = [] if insufficient else extract_citations(raw_answer, retrieved_chunks)

    return {
        "answer": raw_answer.strip(),
        "insufficient_context": insufficient,
        "citations": citations,
        "retrieved_chunks": retrieved_chunks,
        "retrieval_ms": retrieval_ms,
        "generation_ms": gen_ms,
        "total_ms": total_ms,
        "error": err,
    }


def evaluate_configuration(
    dataset: List[EvaluationExample],
    config_name: str,
    top_k: int,
    use_hybrid: bool,
    use_reranker: bool,
) -> Dict[str, Any]:
    """Run all dataset queries against a specific configuration and aggregate metrics."""
    print(f"\n[BENCHMARK] Running: {config_name} (top_k={top_k}, hybrid={use_hybrid}, rerank={use_reranker})...")
    
    precisions = []
    recalls = []
    mrrs = []
    ndcgs = []
    
    exact_matches = []
    judge_scores = []
    faithfulness_list = []
    relevance_list = []
    context_prec_list = []
    context_rec_list = []
    
    groundedness_list = []
    answer_relevance_list = []
    citation_correct_count = 0
    refusal_correct_count = 0
    refusal_total = 0
    hallucination_count = 0  # Responses with claims not supported by context
    
    total_latencies = []
    retrieval_latencies = []
    generation_latencies = []
    error_count = 0

    t_bench_start = time.perf_counter()

    for ex in dataset:
        resp = execute_custom_pipeline(
            question=ex.question,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )

        if resp["error"]:
            error_count += 1

        total_latencies.append(resp["total_ms"])
        retrieval_latencies.append(resp["retrieval_ms"])
        generation_latencies.append(resp["generation_ms"])

        retrieved = resp["retrieved_chunks"]

        # 1. Retrieval Metrics
        k_val = len(retrieved)
        if not ex.expected_document:
            p_at_k = 1.0 if k_val == 0 else 0.0
            r_at_k = 1.0 if k_val == 0 else 0.0
            rr = 1.0 if k_val == 0 else 0.0
        else:
            if k_val == 0:
                p_at_k = 0.0
                r_at_k = 0.0
                rr = 0.0
            else:
                relevant_hits = 0
                rr = 0.0
                for rank, chk in enumerate(retrieved, start=1):
                    hit = (chk.filename == ex.expected_document) or any(
                        p.lower() in chk.content.lower() for p in ex.expected_passages
                    )
                    if hit:
                        relevant_hits += 1
                        if rr == 0.0:
                            rr = 1.0 / rank
                p_at_k = relevant_hits / k_val
                r_at_k = 1.0 if relevant_hits > 0 else 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        mrrs.append(rr)

        ndcg = calculate_ndcg_at_k(retrieved, ex.expected_document, ex.expected_passages, top_k)
        ndcgs.append(ndcg)

        # 2. Generation & Hallucination Metrics
        em = compute_exact_match(
            answer=resp["answer"],
            expected_answer=ex.expected_answer,
            key_facts=ex.key_facts,
            is_insufficient_detected=resp["insufficient_context"],
            expected_insufficient=ex.is_insufficient_context,
        )
        exact_matches.append(em)

        j_score, _ = compute_llm_as_judge(
            question=ex.question,
            generated_answer=resp["answer"],
            expected_answer=ex.expected_answer,
            context_chunks=retrieved,
            is_insufficient_detected=resp["insufficient_context"],
            expected_insufficient=ex.is_insufficient_context,
        )
        judge_scores.append(j_score)

        faith = calculate_ragas_faithfulness(resp["answer"], retrieved, resp["insufficient_context"])
        faithfulness_list.append(faith)
        
        # Hallucination check: if answer makes factual statements not in context
        if not resp["insufficient_context"] and faith < 0.60:
            hallucination_count += 1

        ans_rel = calculate_ragas_answer_relevance(ex.question, resp["answer"], resp["insufficient_context"])
        relevance_list.append(ans_rel)

        c_prec = calculate_ragas_context_precision(retrieved, ex.expected_document, ex.expected_passages)
        context_prec_list.append(c_prec)

        c_rec = calculate_ragas_context_recall(retrieved, ex.expected_passages, ex.key_facts)
        context_rec_list.append(c_rec)

        g_score = calculate_groundedness(resp["answer"], retrieved, resp["insufficient_context"])
        groundedness_list.append(g_score)

        if verify_citation_correctness(resp["citations"], retrieved, resp["insufficient_context"]):
            citation_correct_count += 1

        if ex.is_insufficient_context:
            refusal_total += 1
            if resp["insufficient_context"]:
                refusal_correct_count += 1

    bench_wall_time = time.perf_counter() - t_bench_start
    qps = round(len(dataset) / bench_wall_time, 2) if bench_wall_time > 0 else 0.0

    total_samples = len(dataset)
    refusal_acc = (refusal_correct_count / refusal_total) if refusal_total > 0 else 1.0
    hallucination_rate = hallucination_count / total_samples

    return {
        "config_name": config_name,
        "top_k": top_k,
        "use_hybrid": use_hybrid,
        "use_reranker": use_reranker,
        "total_queries": total_samples,
        "qps": qps,
        "error_rate_pct": round((error_count / total_samples) * 100, 2),
        "mean_latency_ms": round(float(np.mean(total_latencies)), 2),
        "p50_latency_ms": round(float(np.percentile(total_latencies, 50)), 2),
        "p90_latency_ms": round(float(np.percentile(total_latencies, 90)), 2),
        "p95_latency_ms": round(float(np.percentile(total_latencies, 95)), 2),
        "retrieval_latency_ms": round(float(np.mean(retrieval_latencies)), 2),
        "generation_latency_ms": round(float(np.mean(generation_latencies)), 2),
        "precision_at_k": round(float(np.mean(precisions)), 4),
        "recall_at_k": round(float(np.mean(recalls)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "ndcg_at_k": round(float(np.mean(ndcgs)), 4),
        "exact_match": round(float(np.mean(exact_matches)), 4),
        "llm_judge": round(float(np.mean(judge_scores)), 4),
        "ragas_faithfulness": round(float(np.mean(faithfulness_list)), 4),
        "ragas_answer_relevance": round(float(np.mean(relevance_list)), 4),
        "ragas_context_precision": round(float(np.mean(context_prec_list)), 4),
        "ragas_context_recall": round(float(np.mean(context_rec_list)), 4),
        "groundedness": round(float(np.mean(groundedness_list)), 4),
        "citation_correctness": round(citation_correct_count / total_samples, 4),
        "refusal_accuracy": round(refusal_acc, 4),
        "hallucination_rate": round(hallucination_rate, 4),
    }


def generate_charts(results: List[Dict[str, Any]], output_dir: Path):
    """Generate high-resolution PNG charts comparing the benchmark configurations."""
    df = pd.DataFrame(results)

    # Styling
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    colors = ["#2B6CB0", "#2C7A7B", "#D69E2E", "#3182CE", "#805AD5"]

    # Chart 1: Retrieval Metrics Comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    x = np.arange(len(df))
    width = 0.2

    ax.bar(x - 1.5*width, df["precision_at_k"] * 100, width, label="Precision@K (%)", color="#2B6CB0")
    ax.bar(x - 0.5*width, df["recall_at_k"] * 100, width, label="Recall@K (%)", color="#2C7A7B")
    ax.bar(x + 0.5*width, df["mrr"] * 100, width, label="MRR (%)", color="#D69E2E")
    ax.bar(x + 1.5*width, df["ndcg_at_k"] * 100, width, label="NDCG@K (%)", color="#805AD5")

    ax.set_title("Retrieval Quality Across Architectural Configurations", fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df["config_name"], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    chart1_path = output_dir / "retrieval_comparison.png"
    plt.savefig(chart1_path)
    plt.close()
    print(f"[CHART] Saved: {chart1_path}")

    # Chart 2: Latency Percentiles (Mean, P50, P90, P95)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.plot(df["config_name"], df["mean_latency_ms"], marker="o", linewidth=2.5, label="Mean Latency (ms)", color="#3182CE")
    ax.plot(df["config_name"], df["p50_latency_ms"], marker="s", linewidth=2, linestyle="--", label="P50 (Median) (ms)", color="#38A169")
    ax.plot(df["config_name"], df["p90_latency_ms"], marker="^", linewidth=2, linestyle="-.", label="P90 (ms)", color="#DD6B20")
    ax.plot(df["config_name"], df["p95_latency_ms"], marker="d", linewidth=2, linestyle=":", label="P95 (ms)", color="#E53E3E")

    ax.set_title("Response Latency Percentiles Across Configurations", fontsize=14, fontweight="bold", pad=12)
    ax.set_xticklabels(df["config_name"], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Latency (Milliseconds)", fontsize=11)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    chart2_path = output_dir / "latency_percentiles.png"
    plt.savefig(chart2_path)
    plt.close()
    print(f"[CHART] Saved: {chart2_path}")

    # Chart 3: RAGAS Metrics Scorecard
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.bar(x - 1.5*width, df["ragas_faithfulness"] * 100, width, label="Faithfulness (%)", color="#38A169")
    ax.bar(x - 0.5*width, df["ragas_answer_relevance"] * 100, width, label="Answer Relevance (%)", color="#3182CE")
    ax.bar(x + 0.5*width, df["ragas_context_precision"] * 100, width, label="Context Precision (%)", color="#805AD5")
    ax.bar(x + 1.5*width, df["ragas_context_recall"] * 100, width, label="Context Recall (%)", color="#DD6B20")

    ax.set_title("RAGAS Generation & Context Alignment Scorecard", fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df["config_name"], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    chart3_path = output_dir / "ragas_scorecard.png"
    plt.savefig(chart3_path)
    plt.close()
    print(f"[CHART] Saved: {chart3_path}")

    # Chart 4: Retrieval Quality vs Latency Trade-off
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    scatter = ax.scatter(
        df["mean_latency_ms"],
        df["precision_at_k"] * 100,
        s=df["recall_at_k"] * 300,
        c=df["top_k"],
        cmap="viridis",
        alpha=0.85,
        edgecolors="black",
        linewidth=1.5,
    )
    for i, row in df.iterrows():
        ax.annotate(
            row["config_name"],
            (row["mean_latency_ms"] + 0.5, row["precision_at_k"] * 100 + 0.4),
            fontsize=8,
            fontweight="bold",
        )

    ax.set_title("Trade-Off: Mean Latency vs Retrieval Precision@K", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Latency (ms)", fontsize=11)
    ax.set_ylabel("Precision@K (%)", fontsize=11)
    cbar = plt.colorbar(scatter)
    cbar.set_label("Top-K Value", fontsize=10)
    plt.tight_layout()
    chart4_path = output_dir / "ablation_tradeoff.png"
    plt.savefig(chart4_path)
    plt.close()
    print(f"[CHART] Saved: {chart4_path}")


def main():
    print("=" * 70)
    print("   QUANTITATIVE RAG BENCHMARK & REPRODUCIBILITY SUITE   ")
    print("=" * 70)

    ensure_corpus_indexed()

    dataset_path = PROJECT_ROOT / "RAG_Evaluation_Results/RAG_Evaluation_Dataset.json"
    if not dataset_path.exists():
        dataset_path = PROJECT_ROOT / "data/evaluation/dataset.json"

    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    dataset = [EvaluationExample(**item) for item in raw_data]
    print(f"[INFO] Loaded evaluation dataset with {len(dataset)} verified test examples.")

    # Configurations to evaluate
    configurations = [
        {
            "config_name": "1. Pure Dense (K=4)",
            "top_k": 4,
            "use_hybrid": False,
            "use_reranker": False,
        },
        {
            "config_name": "2. Hybrid BM25+Dense (K=4)",
            "top_k": 4,
            "use_hybrid": True,
            "use_reranker": False,
        },
        {
            "config_name": "3. Full Pipeline (K=2)",
            "top_k": 2,
            "use_hybrid": True,
            "use_reranker": True,
        },
        {
            "config_name": "4. Full Pipeline (K=4, Default)",
            "top_k": 4,
            "use_hybrid": True,
            "use_reranker": True,
        },
        {
            "config_name": "5. Full Pipeline (K=8)",
            "top_k": 8,
            "use_hybrid": True,
            "use_reranker": True,
        },
    ]

    results = []
    for cfg in configurations:
        res = evaluate_configuration(
            dataset=dataset,
            config_name=cfg["config_name"],
            top_k=cfg["top_k"],
            use_hybrid=cfg["use_hybrid"],
            use_reranker=cfg["use_reranker"],
        )
        results.append(res)

    out_dir = PROJECT_ROOT / "RAG_Evaluation_Results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    csv_path = out_dir / "RAG_Benchmark_Results.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print(f"\n[SUCCESS] Benchmark CSV persisted: {csv_path}")

    # Generate visual charts
    generate_charts(results, out_dir)

    # Print summary table
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY RESULTS TABLE:")
    print("=" * 70)
    summary_cols = [
        "config_name", "top_k", "precision_at_k", "recall_at_k", "mrr",
        "ndcg_at_k", "ragas_faithfulness", "mean_latency_ms", "p95_latency_ms", "qps"
    ]
    print(df[summary_cols].to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
