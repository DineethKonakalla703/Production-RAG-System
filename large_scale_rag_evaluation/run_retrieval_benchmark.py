"""Unified Retrieval Benchmark Runner using app.services.* exclusively.

Benchmarks 5 retrieval configurations through app.services.retrieval.retrieve_with_breakdown:
- Config A: BM25 Only (bm25_only)
- Config B: Dense Retrieval Only via MiniLM + ChromaDB (dense_only)
- Config C: Hybrid Linear Fusion (hybrid_linear)
- Config D: Hybrid + Reciprocal Rank Fusion k=60 (hybrid_rrf)
- Config E: Hybrid + RRF + TinyBERT Cross-Encoder Reranking (hybrid_rrf_rerank)

Computes:
- Precision@1, @2, @4, @5, @10
- Recall@5, @10, @20 & Hit Rate@5, @10
- MRR@10, nDCG@5, nDCG@10, MAP@10 (plus answer-bearing secondary metrics)
- Median (P50), P90, P95, P99 warm latencies & cold-start separation
- Wilson 95% CIs, Bootstrap 95% CIs, Exact McNemar & Paired Wilcoxon p-values
- Separate Unanswerable Abstention & Score-Threshold Separation Metrics
"""

import sys
import math
import json
import time
import platform
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.embeddings import get_embeddings_model
from app.services.reranker import get_hf_cross_encoder
from app.services.vector_store import VectorStoreManager
from app.services.hybrid_retrieval import BM25Manager
from app.services.retrieval import retrieve_with_breakdown

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

BENCHMARK_SCALES = {
    "small": {
        "label": "Small SQuAD v2.0 Dev (1,000 passages, 100 queries)",
        "corpus_path": BASE_DIR / "corpus_1000.json",
        "queries_path": BASE_DIR / "queries_100.json",
        "chroma_dir": BASE_DIR / "chroma_db",
        "collection_name": "squad_small_1000",
        "bm25_cache": DATA_DIR / "bm25_1000.pkl",
        "summary_csv": BASE_DIR / "retrieval_benchmark_results.csv",
        "per_query_csv": BASE_DIR / "per_query_metrics.csv",
        "latency_csv": BASE_DIR / "latency_and_scalability.csv",
        "stats_json": BASE_DIR / "statistical_analysis_unified.json",
        "abstention_csv": BASE_DIR / "unanswerable_abstention_results.csv",
    },
    "medium_5k": {
        "label": "Medium Held-Out SQuAD v2.0 Train (5,000 passages, 600 queries)",
        "corpus_path": BASE_DIR / "corpus_5000.json",
        "queries_path": BASE_DIR / "queries_600.json",
        "chroma_dir": BASE_DIR / "chroma_db_5k",
        "collection_name": "squad_medium_5000",
        "bm25_cache": DATA_DIR / "bm25_5000.pkl",
        "summary_csv": BASE_DIR / "retrieval_benchmark_results_5k.csv",
        "per_query_csv": BASE_DIR / "per_query_metrics_5k.csv",
        "latency_csv": BASE_DIR / "latency_and_scalability_5k.csv",
        "stats_json": BASE_DIR / "statistical_analysis_5k.json",
        "abstention_csv": BASE_DIR / "unanswerable_abstention_results_5k.csv",
    },
}


def compute_dcg_at_k(relevance_scores: List[float], k: int) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance_scores[:k]) if rel > 0)


def compute_ndcg_at_k(relevance_scores: List[float], k: int) -> float:
    dcg = compute_dcg_at_k(relevance_scores, k)
    idcg = compute_dcg_at_k(sorted(relevance_scores, reverse=True), k)
    return round(dcg / idcg, 4) if idcg > 0.0 else 0.0


def compute_average_precision_at_k(relevance_scores: List[float], k: int) -> float:
    num_hits = 0
    score_sum = 0.0
    for i, rel in enumerate(relevance_scores[:k], start=1):
        if rel > 0:
            num_hits += 1
            score_sum += num_hits / i
    total_rel = sum(relevance_scores[:k])
    return round(score_sum / min(k, max(1.0, total_rel)), 4) if total_rel > 0 else 0.0


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = p + (z ** 2) / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)
    return [round(max(0.0, (center - margin) / denom), 4), round(min(1.0, (center + margin) / denom), 4)]


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = np.mean(values[idx])
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def exact_mcnemar_pvalue(a_binary: np.ndarray, b_binary: np.ndarray) -> Dict[str, Any]:
    e_wins = int(np.sum((a_binary == 1) & (b_binary == 0)))
    b_wins = int(np.sum((a_binary == 0) & (b_binary == 1)))
    n_disc = e_wins + b_wins
    pval = float(stats.binomtest(e_wins, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"config_e_wins": e_wins, "comparator_wins": b_wins, "discordant": n_disc, "exact_mcnemar_p": round(pval, 6)}


def safe_wilcoxon_pvalue(a_vals: np.ndarray, b_vals: np.ndarray) -> float:
    diffs = a_vals - b_vals
    if np.all(diffs == 0):
        return 1.0
    _, pval = stats.wilcoxon(a_vals, b_vals)
    return float(pval)


def main():
    parser = argparse.ArgumentParser(description="Run unified retrieval benchmark through app.services.")
    parser.add_argument("--scale", choices=list(BENCHMARK_SCALES.keys()), default="small")
    args = parser.parse_args()

    cfg_meta = BENCHMARK_SCALES[args.scale]
    settings = get_settings()

    if settings.EMBEDDING_PROVIDER != "sentence-transformers":
        raise RuntimeError(f"Expected sentence-transformers embeddings, got '{settings.EMBEDDING_PROVIDER}'")
    if settings.RERANKER_PROVIDER != "cross-encoder":
        raise RuntimeError(f"Expected cross-encoder reranker, got '{settings.RERANKER_PROVIDER}'")

    print("=" * 80)
    print(f"UNIFIED APP-PIPELINE RETRIEVAL BENCHMARK: {cfg_meta['label']}")
    print(f"Embed: {settings.EMBEDDING_MODEL} ({settings.EMBEDDING_DIM}d) | Reranker: {settings.RERANKER_MODEL}")
    print("=" * 80)

    with open(cfg_meta["corpus_path"], "r", encoding="utf-8") as f:
        corpus = json.load(f)
    corpus_dict = {c["passage_id"]: c for c in corpus}

    with open(cfg_meta["queries_path"], "r", encoding="utf-8") as f:
        queries = json.load(f)

    answerables = [q for q in queries if not q["is_unanswerable"]]
    unanswerables = [q for q in queries if q["is_unanswerable"]]
    print(f"[DATA] Passages: {len(corpus)} | Queries: {len(queries)} ({len(answerables)} ans, {len(unanswerables)} unans)")

    # Pre-warm unified models and bind isolated store/BM25 manager
    get_embeddings_model()
    get_hf_cross_encoder()
    store = VectorStoreManager(
        persist_dir=cfg_meta["chroma_dir"],
        collection_name=cfg_meta["collection_name"],
        auto_migrate=False,
    )
    bm25_mgr = BM25Manager(vector_store=store)
    if not bm25_mgr.load_cache(cfg_meta["bm25_cache"]):
        bm25_mgr.save_cache(cfg_meta["bm25_cache"])

    configs = [
        {"id": "config_a", "name": "A. BM25 Only", "strategy": "bm25_only"},
        {"id": "config_b", "name": "B. Dense Retrieval Only (MiniLM)", "strategy": "dense_only"},
        {"id": "config_c", "name": "C. Hybrid (Linear Fusion)", "strategy": "hybrid_linear"},
        {"id": "config_d", "name": "D. Hybrid + RRF (k=60)", "strategy": "hybrid_rrf"},
        {"id": "config_e", "name": "E. Hybrid + RRF + Cross-Encoder (TinyBERT)", "strategy": "hybrid_rrf_rerank"},
    ]

    all_per_query_rows = []
    summary_results = []
    latency_summary = []

    for cfg in configs:
        print(f"\n--- Running {cfg['name']} ({cfg['strategy']}) via app.services.retrieval ---")
        total_latencies = []
        retrieval_latencies = []
        rerank_latencies = []
        cfg_query_rows = []

        for q in queries:
            q_text = q["question"]
            is_unans = bool(q["is_unanswerable"])
            gt_pid = q.get("ground_truth_passage_id")
            gt_answers = q.get("ground_truth_answers", [])

            chunks, breakdown = retrieve_with_breakdown(
                question=q_text,
                top_k=20,
                candidate_pool=20,
                score_threshold=0.0,
                strategy=cfg["strategy"],
                store=store,
                bm25_mgr=bm25_mgr,
            )

            total_latencies.append(breakdown["total_ms"])
            retrieval_latencies.append(breakdown["retrieval_stage_ms"])
            rerank_latencies.append(breakdown["rerank_ms"])

            top_20_ids = [c.chunk_id for c in chunks[:20]]
            top1_score = chunks[0].score if chunks else 0.0

            rel_primary = [1.0 if pid == gt_pid else 0.0 for pid in top_20_ids]
            rel_answer = [
                1.0 if (gt_answers and any(ans.lower() in corpus_dict[pid]["content"].lower() for ans in gt_answers)) else 0.0
                for pid in top_20_ids
            ]

            first_rank_primary = (rel_primary.index(1.0) + 1) if 1.0 in rel_primary else None
            first_rank_answer = (rel_answer.index(1.0) + 1) if 1.0 in rel_answer else None

            rr_10_primary = (1.0 / first_rank_primary) if (first_rank_primary and first_rank_primary <= 10) else 0.0
            rr_10_answer = (1.0 / first_rank_answer) if (first_rank_answer and first_rank_answer <= 10) else 0.0

            row = {
                "config_id": cfg["id"],
                "config_name": cfg["name"],
                "strategy": cfg["strategy"],
                "query_id": q["query_id"],
                "is_unanswerable": is_unans,
                "top1_score": round(float(top1_score), 4),
                "first_rank_primary": first_rank_primary if first_rank_primary else -1,
                "first_rank_answer_bearing": first_rank_answer if first_rank_answer else -1,
                "p_at_1": (rel_primary[0] if len(rel_primary) >= 1 else 0.0) if not is_unans else 0.0,
                "p_at_2": (sum(rel_primary[:2]) / 2.0) if not is_unans else 0.0,
                "p_at_4": (sum(rel_primary[:4]) / 4.0) if not is_unans else 0.0,
                "p_at_5": (sum(rel_primary[:5]) / 5.0) if not is_unans else 0.0,
                "p_at_10": (sum(rel_primary[:10]) / 10.0) if not is_unans else 0.0,
                "hit_at_5": (1.0 if (first_rank_primary and first_rank_primary <= 5) else 0.0) if not is_unans else 0.0,
                "hit_at_10": (1.0 if (first_rank_primary and first_rank_primary <= 10) else 0.0) if not is_unans else 0.0,
                "recall_at_5": (1.0 if (first_rank_primary and first_rank_primary <= 5) else 0.0) if not is_unans else 0.0,
                "recall_at_10": (1.0 if (first_rank_primary and first_rank_primary <= 10) else 0.0) if not is_unans else 0.0,
                "recall_at_20": (1.0 if (first_rank_primary and first_rank_primary <= 20) else 0.0) if not is_unans else 0.0,
                "mrr_at_10_primary": rr_10_primary if not is_unans else 0.0,
                "ndcg_at_5_primary": compute_ndcg_at_k(rel_primary, 5) if not is_unans else 0.0,
                "ndcg_at_10_primary": compute_ndcg_at_k(rel_primary, 10) if not is_unans else 0.0,
                "map_at_10_primary": compute_average_precision_at_k(rel_primary, 10) if not is_unans else 0.0,
                "mrr_at_10_answer_bearing": rr_10_answer if not is_unans else 0.0,
                "ndcg_at_5_answer_bearing": compute_ndcg_at_k(rel_answer, 5) if not is_unans else 0.0,
                "ndcg_at_10_answer_bearing": compute_ndcg_at_k(rel_answer, 10) if not is_unans else 0.0,
                "retrieval_ms": breakdown["retrieval_stage_ms"],
                "rerank_ms": breakdown["rerank_ms"],
                "total_ms": breakdown["total_ms"],
            }
            all_per_query_rows.append(row)
            cfg_query_rows.append(row)

        ans_rows = [r for r in cfg_query_rows if not r["is_unanswerable"]]
        warm_tot = total_latencies[1:]
        warm_ret = retrieval_latencies[1:]
        warm_rer = rerank_latencies[1:]

        summary = {
            "configuration": cfg["name"],
            "strategy": cfg["strategy"],
            "corpus_chunks": len(corpus),
            "eval_queries": len(queries),
            "answerable_queries": len(ans_rows),
            "unanswerable_queries": len(unanswerables),
            "precision_at_1": round(float(np.mean([r["p_at_1"] for r in ans_rows])), 4),
            "precision_at_2": round(float(np.mean([r["p_at_2"] for r in ans_rows])), 4),
            "precision_at_4": round(float(np.mean([r["p_at_4"] for r in ans_rows])), 4),
            "precision_at_5": round(float(np.mean([r["p_at_5"] for r in ans_rows])), 4),
            "precision_at_10": round(float(np.mean([r["p_at_10"] for r in ans_rows])), 4),
            "recall_at_5": round(float(np.mean([r["recall_at_5"] for r in ans_rows])), 4),
            "recall_at_10": round(float(np.mean([r["recall_at_10"] for r in ans_rows])), 4),
            "recall_at_20": round(float(np.mean([r["recall_at_20"] for r in ans_rows])), 4),
            "hit_rate_at_5": round(float(np.mean([r["hit_at_5"] for r in ans_rows])), 4),
            "hit_rate_at_10": round(float(np.mean([r["hit_at_10"] for r in ans_rows])), 4),
            "mrr_at_10_primary": round(float(np.mean([r["mrr_at_10_primary"] for r in ans_rows])), 4),
            "ndcg_at_5_primary": round(float(np.mean([r["ndcg_at_5_primary"] for r in ans_rows])), 4),
            "ndcg_at_10_primary": round(float(np.mean([r["ndcg_at_10_primary"] for r in ans_rows])), 4),
            "map_at_10_primary": round(float(np.mean([r["map_at_10_primary"] for r in ans_rows])), 4),
            "mrr_at_10_answer_bearing": round(float(np.mean([r["mrr_at_10_answer_bearing"] for r in ans_rows])), 4),
            "ndcg_at_5_answer_bearing": round(float(np.mean([r["ndcg_at_5_answer_bearing"] for r in ans_rows])), 4),
            "ndcg_at_10_answer_bearing": round(float(np.mean([r["ndcg_at_10_answer_bearing"] for r in ans_rows])), 4),
            "cold_start_latency_ms": round(float(total_latencies[0]), 2),
            "mean_warm_latency_ms": round(float(np.mean(warm_tot)), 2),
            "p50_warm_latency_ms": round(float(np.percentile(warm_tot, 50)), 2),
            "p90_warm_latency_ms": round(float(np.percentile(warm_tot, 90)), 2),
            "p95_warm_latency_ms": round(float(np.percentile(warm_tot, 95)), 2),
            "p99_warm_latency_ms": round(float(np.percentile(warm_tot, 99)), 2),
            "mean_retrieval_ms": round(float(np.mean(warm_ret)), 2),
            "mean_rerank_ms": round(float(np.mean(warm_rer)), 2),
        }
        summary_results.append(summary)
        latency_summary.append({
            "configuration": cfg["name"],
            "cold_start_ms": summary["cold_start_latency_ms"],
            "mean_ms": summary["mean_warm_latency_ms"],
            "p50_ms": summary["p50_warm_latency_ms"],
            "p90_ms": summary["p90_warm_latency_ms"],
            "p95_ms": summary["p95_warm_latency_ms"],
            "p99_ms": summary["p99_warm_latency_ms"],
            "retrieval_mean_ms": summary["mean_retrieval_ms"],
            "rerank_mean_ms": summary["mean_rerank_ms"],
        })
        print(
            f"  P@1={summary['precision_at_1']:.2%} | Hit@5={summary['hit_rate_at_5']:.2%} | "
            f"MRR@10={summary['mrr_at_10_primary']:.4f} | nDCG@5={summary['ndcg_at_5_primary']:.4f} | "
            f"P50={summary['p50_warm_latency_ms']}ms | P95={summary['p95_warm_latency_ms']}ms"
        )

    df_summary = pd.DataFrame(summary_results)
    df_per_query = pd.DataFrame(all_per_query_rows)
    df_latency = pd.DataFrame(latency_summary)

    df_summary.to_csv(cfg_meta["summary_csv"], index=False)
    df_per_query.to_csv(cfg_meta["per_query_csv"], index=False)
    df_latency.to_csv(cfg_meta["latency_csv"], index=False)

    # Confidence intervals & significance tests
    ans_df = df_per_query[~df_per_query["is_unanswerable"]]
    ci_report: Dict[str, Any] = {
        "scale": args.scale,
        "hardware_platform": platform.platform(),
        "models": {
            "embedding": settings.EMBEDDING_MODEL,
            "embedding_dim": settings.EMBEDDING_DIM,
            "reranker": settings.RERANKER_MODEL,
            "rrf_k": settings.RRF_K,
            "candidate_pool": 20,
        },
        "confidence_intervals_95": {},
        "paired_comparisons": {},
    }
    n_ans = len(answerables)
    for cfg in configs:
        sub = ans_df[ans_df["config_id"] == cfg["id"]]
        p1_hits = int(sub["p_at_1"].sum())
        h5_hits = int(sub["hit_at_5"].sum())
        ci_report["confidence_intervals_95"][cfg["id"]] = {
            "p_at_1_wilson_ci": wilson_ci(p1_hits, n_ans),
            "hit_at_5_wilson_ci": wilson_ci(h5_hits, n_ans),
            "mrr_at_10_bootstrap_ci": bootstrap_mean_ci(sub["mrr_at_10_primary"].to_numpy()),
            "ndcg_at_5_bootstrap_ci": bootstrap_mean_ci(sub["ndcg_at_5_primary"].to_numpy()),
        }

    e_sub = ans_df[ans_df["config_id"] == "config_e"].sort_values("query_id")
    for comp_id, comp_label in [("config_a", "BM25"), ("config_b", "Dense"), ("config_d", "Hybrid_RRF")]:
        c_sub = ans_df[ans_df["config_id"] == comp_id].sort_values("query_id")
        ci_report["paired_comparisons"][f"config_e_vs_{comp_id}"] = {
            "comparator": comp_label,
            "p_at_1_mcnemar": exact_mcnemar_pvalue(e_sub["p_at_1"].to_numpy(), c_sub["p_at_1"].to_numpy()),
            "hit_at_5_mcnemar": exact_mcnemar_pvalue(e_sub["hit_at_5"].to_numpy(), c_sub["hit_at_5"].to_numpy()),
            "mrr_at_10_wilcoxon_p": round(safe_wilcoxon_pvalue(e_sub["mrr_at_10_primary"].to_numpy(), c_sub["mrr_at_10_primary"].to_numpy()), 6),
            "ndcg_at_5_wilcoxon_p": round(safe_wilcoxon_pvalue(e_sub["ndcg_at_5_primary"].to_numpy(), c_sub["ndcg_at_5_primary"].to_numpy()), 6),
        }

    # Separate Unanswerable Abstention Evaluation on Config E
    e_all = df_per_query[df_per_query["config_id"] == "config_e"]
    e_ans_scores = e_all[~e_all["is_unanswerable"]]["top1_score"].to_numpy()
    e_unans_scores = e_all[e_all["is_unanswerable"]]["top1_score"].to_numpy()

    mw_stat, mw_p = stats.mannwhitneyu(e_ans_scores, e_unans_scores, alternative="greater")
    ci_report["unanswerable_score_separation"] = {
        "answerable_top1_mean": round(float(np.mean(e_ans_scores)), 4),
        "answerable_top1_median": round(float(np.median(e_ans_scores)), 4),
        "unanswerable_top1_mean": round(float(np.mean(e_unans_scores)), 4),
        "unanswerable_top1_median": round(float(np.median(e_unans_scores)), 4),
        "mann_whitney_u_p": round(float(mw_p), 6),
    }

    abstention_rows = []
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        tn = int(np.sum(e_unans_scores < thr))
        fp = int(np.sum(e_unans_scores >= thr))
        tp = int(np.sum(e_ans_scores >= thr))
        fn = int(np.sum(e_ans_scores < thr))
        abstention_rate = tn / max(1, len(e_unans_scores))
        false_refusal_rate = fn / max(1, len(e_ans_scores))
        balanced_acc = 0.5 * (abstention_rate + (tp / max(1, len(e_ans_scores))))
        abstention_rows.append({
            "score_threshold": thr,
            "correct_abstentions": tn,
            "total_unanswerable": len(e_unans_scores),
            "abstention_rate": round(abstention_rate, 4),
            "unsupported_pass_rate": round(fp / max(1, len(e_unans_scores)), 4),
            "false_refusals_on_answerables": fn,
            "false_refusal_rate": round(false_refusal_rate, 4),
            "balanced_answerability_accuracy": round(balanced_acc, 4),
        })

    pd.DataFrame(abstention_rows).to_csv(cfg_meta["abstention_csv"], index=False)
    with open(cfg_meta["stats_json"], "w", encoding="utf-8") as f:
        json.dump(ci_report, f, indent=2)

    print(f"\n[SAVED] {cfg_meta['summary_csv']}")
    print(f"[SAVED] {cfg_meta['stats_json']}")
    print(f"[SAVED] {cfg_meta['abstention_csv']}")


if __name__ == "__main__":
    main()
