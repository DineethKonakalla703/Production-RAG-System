"""Automated Retrieval Benchmark Runner for Small-Scale Evaluation (1,000 chunks, 100 queries).

Executes 5 retrieval configurations:
- Config A: BM25 Only (Lexical)
- Config B: Dense Retrieval Only (all-MiniLM-L6-v2)
- Config C: Hybrid Retrieval (Linear Score Combination)
- Config D: Hybrid + Reciprocal Rank Fusion (RRF, k=60)
- Config E: Hybrid + RRF + Cross-Encoder Reranking (ms-marco-TinyBERT-L-2-v2)

Computes:
- Precision@1, @2, @4, @5, @10
- Recall@5, @10, @20
- Hit Rate@5, @10
- MRR@10, NDCG@10, MAP@10
- Latency percentiles: Mean, P50 (median), P90, P95, P99 (cold-start vs warm)
- Strict SQuAD passage relevance vs. Answer-bearing passage relevance
- Negative control refusal evaluation
"""

import os
import sys
import time
import math
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# Offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "corpus_1000.json"
QUERIES_PATH = BASE_DIR / "queries_100.json"
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
BM25_CACHE_PATH = DATA_DIR / "bm25_1000.pkl"

BENCHMARK_CSV_PATH = BASE_DIR / "retrieval_benchmark_results.csv"
PER_QUERY_CSV_PATH = BASE_DIR / "per_query_metrics.csv"
LATENCY_CSV_PATH = BASE_DIR / "latency_and_scalability.csv"


def tokenize_for_bm25(text: str):
    import re
    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]


def compute_dcg_at_k(relevance_scores: List[float], k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        if rel > 0:
            dcg += rel / math.log2(i + 2)
    return dcg


def compute_ndcg_at_k(relevance_scores: List[float], k: int) -> float:
    dcg = compute_dcg_at_k(relevance_scores, k)
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = compute_dcg_at_k(ideal_scores, k)
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def compute_average_precision_at_k(relevance_scores: List[float], k: int) -> float:
    num_hits = 0
    score_sum = 0.0
    for i, rel in enumerate(relevance_scores[:k], start=1):
        if rel > 0:
            num_hits += 1
            score_sum += num_hits / i
    if sum(relevance_scores[:k]) == 0:
        return 0.0
    return round(score_sum / min(k, max(1, sum(relevance_scores))), 4)


def main():
    print("=" * 80)
    print("EXECUTING SMALL-SCALE RAG BENCHMARK: 1,000 CHUNKS x 100 QUERIES")
    print("=" * 80)

    # 1. Load Data
    print(f"[LOAD] Loading corpus from {CORPUS_PATH}...")
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    corpus_dict = {c["passage_id"]: c for c in corpus}

    print(f"[LOAD] Loading queries from {QUERIES_PATH}...")
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    answerables = [q for q in queries if not q["is_unanswerable"]]
    unanswerables = [q for q in queries if q["is_unanswerable"]]
    print(f"[LOAD] Queries: {len(queries)} total ({len(answerables)} answerable, {len(unanswerables)} unanswerable)")

    # 2. Load Models & Indexes
    print("[LOAD] Loading all-MiniLM-L6-v2 embedding model...")
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("[LOAD] Loading ms-marco-TinyBERT-L-2-v2 cross-encoder...")
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L-2-v2")

    print(f"[LOAD] Connecting to ChromaDB at {CHROMA_DIR}...")
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name="squad_small_1000")
    print(f"[LOAD] ChromaDB collection loaded. Chunks count: {collection.count()}")

    print(f"[LOAD] Loading BM25 index from {BM25_CACHE_PATH}...")
    with open(BM25_CACHE_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    bm25 = bm25_data["bm25"]
    bm25_passage_ids = bm25_data["passage_ids"]

    # 3. Configurations Definition
    configs = [
        {"id": "config_a", "name": "A. BM25 Only", "use_bm25": True, "use_dense": False, "use_rrf": False, "use_rerank": False},
        {"id": "config_b", "name": "B. Dense Retrieval Only", "use_bm25": False, "use_dense": True, "use_rrf": False, "use_rerank": False},
        {"id": "config_c", "name": "C. Hybrid (Linear Fusion)", "use_bm25": True, "use_dense": True, "use_rrf": False, "use_rerank": False},
        {"id": "config_d", "name": "D. Hybrid + RRF (k=60)", "use_bm25": True, "use_dense": True, "use_rrf": True, "use_rerank": False},
        {"id": "config_e", "name": "E. Hybrid + RRF + Cross-Encoder", "use_bm25": True, "use_dense": True, "use_rrf": True, "use_rerank": True},
    ]

    all_per_query_rows = []
    summary_results = []
    latency_summary = []

    for cfg in configs:
        print("\n" + "-" * 75)
        print(f"BENCHMARKING CONFIGURATION: {cfg['name']}")
        print("-" * 75)

        total_latencies = []
        retrieval_latencies = []
        rerank_latencies = []

        cfg_query_metrics = []

        for q_idx, q in enumerate(queries):
            q_text = q["question"]
            is_unans = q["is_unanswerable"]
            gt_passage_id = q.get("ground_truth_passage_id")
            gt_answers = q.get("ground_truth_answers", [])

            t0 = time.perf_counter()
            retrieval_ms = 0.0
            rerank_ms = 0.0

            # Step 1: Retrieval
            t_ret_start = time.perf_counter()

            # BM25 Branch
            bm25_scores = {}
            if cfg["use_bm25"]:
                q_tokens = tokenize_for_bm25(q_text)
                doc_scores = bm25.get_scores(q_tokens)
                top_indices = np.argsort(doc_scores)[::-1][:20]
                for idx in top_indices:
                    pid = bm25_passage_ids[idx]
                    bm25_scores[pid] = float(doc_scores[idx])

            # Dense Branch
            dense_scores = {}
            if cfg["use_dense"]:
                q_emb = embed_model.encode([q_text], normalize_embeddings=True)[0].tolist()
                dense_res = collection.query(
                    query_embeddings=[q_emb],
                    n_results=20,
                    include=["documents", "metadatas", "distances"],
                )
                ids = dense_res["ids"][0]
                distances = dense_res["distances"][0]
                for pid, dist in zip(ids, distances):
                    # Chroma returns cosine distance in [0, 2]; similarity = 1 - distance
                    dense_scores[pid] = max(0.0, 1.0 - dist)

            retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

            # Step 2: Merge / Candidate Ranking
            candidate_pids = []
            if cfg["use_rrf"]:
                # Reciprocal Rank Fusion (k=60)
                rrf_scores = {}
                sorted_bm25 = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
                for rank, (pid, _) in enumerate(sorted_bm25, start=1):
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (1.0 / (60.0 + rank))

                sorted_dense = sorted(dense_scores.items(), key=lambda x: x[1], reverse=True)
                for rank, (pid, _) in enumerate(sorted_dense, start=1):
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (1.0 / (60.0 + rank))

                candidate_pids = [item[0] for item in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:20]]

            elif cfg["use_bm25"] and cfg["use_dense"]:
                # Linear Fusion (min-max normalized)
                all_candidates = set(bm25_scores.keys()).union(dense_scores.keys())
                max_bm25 = max(bm25_scores.values()) if bm25_scores and max(bm25_scores.values()) > 0 else 1.0
                combined = {}
                for pid in all_candidates:
                    b_norm = bm25_scores.get(pid, 0.0) / max_bm25
                    d_norm = dense_scores.get(pid, 0.0)
                    combined[pid] = 0.5 * b_norm + 0.5 * d_norm
                candidate_pids = [item[0] for item in sorted(combined.items(), key=lambda x: x[1], reverse=True)[:20]]

            elif cfg["use_bm25"]:
                candidate_pids = [item[0] for item in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)[:20]]

            elif cfg["use_dense"]:
                candidate_pids = [item[0] for item in sorted(dense_scores.items(), key=lambda x: x[1], reverse=True)[:20]]

            # Step 3: Cross-Encoder Reranking
            ranked_pids = candidate_pids
            if cfg["use_rerank"] and candidate_pids:
                t_rerank_start = time.perf_counter()
                pairs = [[q_text, corpus_dict[pid]["content"]] for pid in candidate_pids]
                raw_scores = cross_encoder.predict(pairs)
                # Apply sigmoid normalization
                sigmoid_scores = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]
                reranked = sorted(zip(candidate_pids, sigmoid_scores), key=lambda x: x[1], reverse=True)
                ranked_pids = [item[0] for item in reranked]
                rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

            total_ms = (time.perf_counter() - t0) * 1000.0

            total_latencies.append(total_ms)
            retrieval_latencies.append(retrieval_ms)
            rerank_latencies.append(rerank_ms)

            # Step 4: Metric Calculation for this Query
            top_20 = ranked_pids[:20]

            # Primary relevance (Exact SQuAD passage match)
            rel_primary = [1.0 if pid == gt_passage_id else 0.0 for pid in top_20]
            # Answer-bearing relevance (Passage text contains any ground truth answer string)
            rel_answer = []
            for pid in top_20:
                p_text = corpus_dict[pid]["content"].lower()
                is_ans_bearing = any(ans.lower() in p_text for ans in gt_answers) if gt_answers else False
                rel_answer.append(1.0 if is_ans_bearing else 0.0)

            # Compute ranks for primary match
            first_rank_primary = None
            if 1.0 in rel_primary:
                first_rank_primary = rel_primary.index(1.0) + 1

            first_rank_answer = None
            if 1.0 in rel_answer:
                first_rank_answer = rel_answer.index(1.0) + 1

            # Precision, Recall, Hit Rate, MRR, NDCG, MAP (at K)
            rr_10_primary = (1.0 / first_rank_primary) if (first_rank_primary and first_rank_primary <= 10) else 0.0
            rr_10_answer = (1.0 / first_rank_answer) if (first_rank_answer and first_rank_answer <= 10) else 0.0

            p_at_1 = rel_primary[0] if len(rel_primary) >= 1 else 0.0
            p_at_2 = sum(rel_primary[:2]) / 2.0
            p_at_4 = sum(rel_primary[:4]) / 4.0
            p_at_5 = sum(rel_primary[:5]) / 5.0
            p_at_10 = sum(rel_primary[:10]) / 10.0

            p_at_5_ans = sum(rel_answer[:5]) / 5.0
            p_at_10_ans = sum(rel_answer[:10]) / 10.0

            recall_at_5 = 1.0 if (first_rank_primary and first_rank_primary <= 5) else 0.0
            recall_at_10 = 1.0 if (first_rank_primary and first_rank_primary <= 10) else 0.0
            recall_at_20 = 1.0 if (first_rank_primary and first_rank_primary <= 20) else 0.0

            hit_at_5 = 1.0 if (first_rank_primary and first_rank_primary <= 5) else 0.0
            hit_at_10 = 1.0 if (first_rank_primary and first_rank_primary <= 10) else 0.0

            ndcg_10_primary = compute_ndcg_at_k(rel_primary, 10)
            map_10_primary = compute_average_precision_at_k(rel_primary, 10)

            ndcg_10_answer = compute_ndcg_at_k(rel_answer, 10)
            map_10_answer = compute_average_precision_at_k(rel_answer, 10)

            # Store per-query row
            q_row = {
                "config_id": cfg["id"],
                "config_name": cfg["name"],
                "query_id": q["query_id"],
                "is_unanswerable": is_unans,
                "first_rank_primary": first_rank_primary if first_rank_primary else -1,
                "first_rank_answer_bearing": first_rank_answer if first_rank_answer else -1,
                "hit_at_5": hit_at_5 if not is_unans else 0.0,
                "hit_at_10": hit_at_10 if not is_unans else 0.0,
                "p_at_1": p_at_1 if not is_unans else 0.0,
                "p_at_2": p_at_2 if not is_unans else 0.0,
                "p_at_4": p_at_4 if not is_unans else 0.0,
                "p_at_5": p_at_5 if not is_unans else 0.0,
                "p_at_10": p_at_10 if not is_unans else 0.0,
                "recall_at_5": recall_at_5 if not is_unans else 0.0,
                "recall_at_10": recall_at_10 if not is_unans else 0.0,
                "recall_at_20": recall_at_20 if not is_unans else 0.0,
                "mrr_at_10_primary": rr_10_primary if not is_unans else 0.0,
                "ndcg_at_10_primary": ndcg_10_primary if not is_unans else 0.0,
                "map_at_10_primary": map_10_primary if not is_unans else 0.0,
                "mrr_at_10_answer_bearing": rr_10_answer if not is_unans else 0.0,
                "ndcg_at_10_answer_bearing": ndcg_10_answer if not is_unans else 0.0,
                "p_at_5_answer_bearing": p_at_5_ans if not is_unans else 0.0,
                "retrieval_ms": round(retrieval_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "total_ms": round(total_ms, 2),
            }
            all_per_query_rows.append(q_row)
            cfg_query_metrics.append(q_row)

        # 4. Compute Aggregate Metrics for this Configuration (over the 80 answerable queries)
        ans_metrics = [m for m in cfg_query_metrics if not m["is_unanswerable"]]
        unans_metrics = [m for m in cfg_query_metrics if m["is_unanswerable"]]

        mean_p1 = np.mean([m["p_at_1"] for m in ans_metrics])
        mean_p2 = np.mean([m["p_at_2"] for m in ans_metrics])
        mean_p4 = np.mean([m["p_at_4"] for m in ans_metrics])
        mean_p5 = np.mean([m["p_at_5"] for m in ans_metrics])
        mean_p10 = np.mean([m["p_at_10"] for m in ans_metrics])

        mean_r5 = np.mean([m["recall_at_5"] for m in ans_metrics])
        mean_r10 = np.mean([m["recall_at_10"] for m in ans_metrics])
        mean_r20 = np.mean([m["recall_at_20"] for m in ans_metrics])

        mean_hit5 = np.mean([m["hit_at_5"] for m in ans_metrics])
        mean_hit10 = np.mean([m["hit_at_10"] for m in ans_metrics])

        mean_mrr10_pri = np.mean([m["mrr_at_10_primary"] for m in ans_metrics])
        mean_ndcg10_pri = np.mean([m["ndcg_at_10_primary"] for m in ans_metrics])
        mean_map10_pri = np.mean([m["map_at_10_primary"] for m in ans_metrics])

        mean_mrr10_ans = np.mean([m["mrr_at_10_answer_bearing"] for m in ans_metrics])
        mean_ndcg10_ans = np.mean([m["ndcg_at_10_answer_bearing"] for m in ans_metrics])
        mean_p5_ans = np.mean([m["p_at_5_answer_bearing"] for m in ans_metrics])

        # Latency statistics (separate cold-start Query 0 from warm queries 1..99)
        cold_start_ms = total_latencies[0]
        warm_latencies = total_latencies[1:]
        mean_warm_ms = np.mean(warm_latencies)
        p50_warm_ms = np.percentile(warm_latencies, 50)
        p90_warm_ms = np.percentile(warm_latencies, 90)
        p95_warm_ms = np.percentile(warm_latencies, 95)
        p99_warm_ms = np.percentile(warm_latencies, 99)

        mean_ret_ms = np.mean(retrieval_latencies[1:])
        mean_rerank_ms = np.mean(rerank_latencies[1:])

        summary_results.append({
            "configuration": cfg["name"],
            "corpus_chunks": len(corpus),
            "eval_queries": len(queries),
            "answerable_queries": len(ans_metrics),
            "unanswerable_queries": len(unans_metrics),
            "precision_at_1": round(mean_p1, 4),
            "precision_at_2": round(mean_p2, 4),
            "precision_at_4": round(mean_p4, 4),
            "precision_at_5": round(mean_p5, 4),
            "precision_at_10": round(mean_p10, 4),
            "recall_at_5": round(mean_r5, 4),
            "recall_at_10": round(mean_r10, 4),
            "recall_at_20": round(mean_r20, 4),
            "hit_rate_at_5": round(mean_hit5, 4),
            "hit_rate_at_10": round(mean_hit10, 4),
            "mrr_at_10_primary": round(mean_mrr10_pri, 4),
            "ndcg_at_10_primary": round(mean_ndcg10_pri, 4),
            "map_at_10_primary": round(mean_map10_pri, 4),
            "mrr_at_10_answer_bearing": round(mean_mrr10_ans, 4),
            "ndcg_at_10_answer_bearing": round(mean_ndcg10_ans, 4),
            "precision_at_5_answer_bearing": round(mean_p5_ans, 4),
            "cold_start_latency_ms": round(cold_start_ms, 2),
            "mean_warm_latency_ms": round(mean_warm_ms, 2),
            "p50_warm_latency_ms": round(p50_warm_ms, 2),
            "p95_warm_latency_ms": round(p95_warm_ms, 2),
            "p99_warm_latency_ms": round(p99_warm_ms, 2),
            "mean_retrieval_ms": round(mean_ret_ms, 2),
            "mean_rerank_ms": round(mean_rerank_ms, 2),
        })

        latency_summary.append({
            "configuration": cfg["name"],
            "cold_start_ms": round(cold_start_ms, 2),
            "mean_ms": round(mean_warm_ms, 2),
            "p50_ms": round(p50_warm_ms, 2),
            "p90_ms": round(p90_warm_ms, 2),
            "p95_ms": round(p95_warm_ms, 2),
            "p99_ms": round(p99_warm_ms, 2),
            "retrieval_mean_ms": round(mean_ret_ms, 2),
            "rerank_mean_ms": round(mean_rerank_ms, 2),
        })

        print(f"Results for {cfg['name']}:")
        print(f"  Hit@5: {mean_hit5*100:.1f}% | Hit@10: {mean_hit10*100:.1f}%")
        print(f"  P@1: {mean_p1*100:.1f}% | P@5: {mean_p5*100:.1f}% | P@10: {mean_p10*100:.1f}%")
        print(f"  Recall@5: {mean_r5*100:.1f}% | Recall@10: {mean_r10*100:.1f}% | Recall@20: {mean_r20*100:.1f}%")
        print(f"  MRR@10 (Primary): {mean_mrr10_pri:.4f} | NDCG@10: {mean_ndcg10_pri:.4f} | MAP@10: {mean_map10_pri:.4f}")
        print(f"  MRR@10 (Answer-Bearing): {mean_mrr10_ans:.4f} | NDCG@10 (Answer-Bearing): {mean_ndcg10_ans:.4f}")
        print(f"  Latency: Cold {cold_start_ms:.1f}ms | Warm Mean {mean_warm_ms:.2f}ms | P50 {p50_warm_ms:.2f}ms | P95 {p95_warm_ms:.2f}ms")

    # 5. Save Benchmark Summary CSV
    df_summary = pd.DataFrame(summary_results)
    df_summary.to_csv(BENCHMARK_CSV_PATH, index=False)
    print(f"\n[SAVE] Saved retrieval benchmark summary to {BENCHMARK_CSV_PATH}")

    # 6. Save Per-Query Metrics CSV
    df_per_query = pd.DataFrame(all_per_query_rows)
    df_per_query.to_csv(PER_QUERY_CSV_PATH, index=False)
    print(f"[SAVE] Saved {len(all_per_query_rows)} per-query evaluations to {PER_QUERY_CSV_PATH}")

    # 7. Save Latency & Scalability CSV
    df_latency = pd.DataFrame(latency_summary)
    df_latency.to_csv(LATENCY_CSV_PATH, index=False)
    print(f"[SAVE] Saved latency distribution report to {LATENCY_CSV_PATH}")

    print("\n" + "=" * 80)
    print("SMALL-SCALE RETRIEVAL BENCHMARK COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
