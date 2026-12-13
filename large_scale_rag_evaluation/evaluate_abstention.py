"""Prepare a fresh disjoint SQuAD v2.0 held-out set and evaluate application-level abstention.

Preserves frozen 1k and 5k benchmark outputs untouched while measuring:
- 1k Dev Set (threshold-selection split)
- 5k Examined Set (strictly labeled as REGRESSION evaluation)
- Fresh 2k Disjoint Held-Out Set (built & frozen prior to execution from unused SQuAD v2.0 train articles + 50 OOD)
"""

import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import reset_settings
from app.services.embeddings import get_embeddings_model, reset_embeddings_cache
from app.services.hybrid_retrieval import BM25Manager
from app.services.retrieval import retrieve_with_breakdown
from app.services.vector_store import VectorStoreManager

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

OOD_QUESTIONS_50 = [
    "What is the maximum payload capacity of the SpaceX Starship rocket to LEO?",
    "How does PostgreSQL synchronous streaming replication ensure zero data loss?",
    "What is the boiling point of liquid helium at standard atmospheric pressure?",
    "Who won the 2024 Tour de France general classification jersey?",
    "What are the primary clinical symptoms of severe vitamin D deficiency?",
    "How does the Raft consensus algorithm handle split-vote leader elections?",
    "What hydration percentage is typical for traditional Italian focaccia dough?",
    "Which TLS 1.3 cipher suites are mandated by RFC 8446?",
    "How many diploid chromosomes does a domestic cat cell contain?",
    "What physical mechanism creates the aurora australis near the South Pole?",
    "How does Kubernetes HorizontalPodAutoscaler compute desired replica counts?",
    "What is the approximate orbital speed of the International Space Station?",
    "How do lithium iron phosphate cathodes differ thermally from NMC cathodes?",
    "What is the MACRS depreciation recovery period for commercial office buildings?",
    "How does CRISPR-Cas9 use PAM sequences during DNA cleavage?",
    "What is the nominal mains voltage in residential buildings in Japan?",
    "What is the first-line emergency medication for acute anaphylactic shock?",
    "How do write-ahead logs differ between B-tree and LSM-tree storage engines?",
    "Who composed the Goldberg Variations BWV 988 for harpsichord?",
    "What happens during an HTTP 429 exponential backoff retry with jitter?",
    "What is the melting point of pure tungsten in degrees Celsius?",
    "How does OAuth 2.0 PKCE mitigate authorization code interception attacks?",
    "What causes Rayleigh scattering to make daytime skies appear blue?",
    "How does ChromaDB HNSW configure cosine similarity indexing?",
    "What is the role of cytochrome c in mitochondrial cellular respiration?",
    "How do NVMe over Fabrics namespaces reduce storage tail latency?",
    "What is the standard gauge width of high-speed Shinkansen railway tracks?",
    "How does TCP BBR congestion control estimate bottleneck bandwidth?",
    "What are the five stages of cellular mitosis in eukaryotes?",
    "How does a Cross-Encoder differ architecturally from a Bi-Encoder?",
    "What is the speed of sound in seawater at 20 degrees Celsius?",
    "How does Argon2id resist GPU and ASIC password-cracking attacks?",
    "What is the primary chemical composition of Saturn's ring system?",
    "How do Transformer models implement scaled dot-product self-attention?",
    "What is the normal resting heart rate range for healthy adult humans?",
    "How does DNSSEC authenticate DNS resource record sets cryptographically?",
    "What enzyme catalyzes carbon fixation in the Calvin cycle?",
    "How does mmap improve sequential file read performance in Linux?",
    "What is the standard aspect ratio of a modern IMAX digital projection screen?",
    "How does Reciprocal Rank Fusion combine heterogeneous ranked lists?",
    "What is the atomic number and standard atomic weight of uranium?",
    "How does WebAuthn passkey authentication bind credentials to origins?",
    "What tectonic process formed the Himalayan mountain range?",
    "How does Python asyncio schedule coroutines on a single-threaded event loop?",
    "What is the half-life of Carbon-14 used in archaeological dating?",
    "How do solid-state electrolytes reduce dendrite formation in batteries?",
    "What is the focal length equivalence of a 50mm lens on an APS-C sensor?",
    "How does Okapi BM25 apply term-frequency saturation parameter k1?",
    "What causes El Nino Southern Oscillation warming phases in the Pacific?",
    "How does Ed25519 achieve fast signature verification with 128-bit security?",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_ndcg5(rel: List[float]) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:5]) if r > 0)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rel, reverse=True)[:5]) if r > 0)
    return (dcg / idcg) if idcg > 0 else 0.0


def build_fresh_heldout_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    corpus_out = BASE_DIR / "corpus_fresh_2000.json"
    queries_out = BASE_DIR / "queries_fresh_300.json"
    manifest_out = BASE_DIR / "dataset_manifest_fresh.json"

    if corpus_out.exists() and queries_out.exists() and manifest_out.exists():
        return (
            json.loads(corpus_out.read_text(encoding="utf-8")),
            json.loads(queries_out.read_text(encoding="utf-8")),
            json.loads(manifest_out.read_text(encoding="utf-8")),
        )

    c1 = json.loads((BASE_DIR / "corpus_1000.json").read_text(encoding="utf-8"))
    c5 = json.loads((BASE_DIR / "corpus_5000.json").read_text(encoding="utf-8"))
    q1 = json.loads((BASE_DIR / "queries_100.json").read_text(encoding="utf-8"))
    q5 = json.loads((BASE_DIR / "queries_600.json").read_text(encoding="utf-8"))

    used_titles: Set[str] = {c["article_title"] for c in c1} | {c["article_title"] for c in c5}
    used_hashes: Set[str] = {c["content_hash"] for c in c1} | {c["content_hash"] for c in c5}
    used_questions: Set[str] = {q["question"].strip().lower() for q in q1} | {q["question"].strip().lower() for q in q5}

    raw_train = json.loads((DATA_DIR / "squad_v2_train.json").read_text(encoding="utf-8"))
    rng = random.Random(202612)

    articles = [a for a in raw_train["data"] if a["title"] not in used_titles]
    rng.shuffle(articles)

    passages: List[Dict[str, Any]] = []
    ans_pool: List[Dict[str, Any]] = []
    unans_pool: List[Dict[str, Any]] = []
    seen_hashes = set(used_hashes)

    for art in articles:
        if len(passages) >= 2000:
            break
        title = art["title"]
        for p_idx, para in enumerate(art["paragraphs"]):
            if len(passages) >= 2000:
                break
            ctx = para["context"].strip()
            chash = hashlib.sha256(ctx.encode("utf-8")).hexdigest()[:16]
            if len(ctx) < 120 or chash in seen_hashes:
                continue
            seen_hashes.add(chash)
            pid = f"fresh_{len(passages):04d}_{chash[:8]}"
            passages.append({
                "passage_id": pid,
                "article_title": title,
                "paragraph_index": p_idx,
                "content": ctx,
                "content_hash": chash,
                "char_count": len(ctx),
                "word_count": len(ctx.split()),
            })
            for qa in para["qas"]:
                q_text = qa["question"].strip()
                if q_text.lower() in used_questions:
                    continue
                if qa.get("is_impossible"):
                    unans_pool.append({
                        "question": q_text,
                        "article_title": title,
                        "source_passage_id": pid,
                        "is_unanswerable": True,
                        "unanswerable_type": "adversarial_entity_matched",
                    })
                elif qa.get("answers"):
                    answers = list({a["text"] for a in qa["answers"] if a.get("text")})
                    if answers:
                        ans_pool.append({
                            "question": q_text,
                            "ground_truth_passage_id": pid,
                            "ground_truth_answers": answers,
                            "is_unanswerable": False,
                            "unanswerable_type": "answerable",
                        })

    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)

    # One query per article/passage where possible for diversity
    selected_ans: List[Dict[str, Any]] = []
    used_pids: Set[str] = set()
    for item in ans_pool:
        if item["ground_truth_passage_id"] not in used_pids:
            used_pids.add(item["ground_truth_passage_id"])
            selected_ans.append(item)
            if len(selected_ans) == 200:
                break

    selected_unans = unans_pool[:50]
    ood_items = [
        {
            "question": q_text,
            "is_unanswerable": True,
            "unanswerable_type": "out_of_domain",
        }
        for q_text in OOD_QUESTIONS_50
    ]

    all_queries: List[Dict[str, Any]] = []
    for i, item in enumerate(selected_ans + selected_unans + ood_items, start=1):
        rec = dict(item)
        rec["query_id"] = f"fresh_q_{i:03d}"
        all_queries.append(rec)

    corpus_out.write_text(json.dumps(passages, indent=2), encoding="utf-8")
    queries_out.write_text(json.dumps(all_queries, indent=2), encoding="utf-8")

    manifest = {
        "benchmark_name": "Fresh Disjoint Held-Out Abstention & Retrieval Evaluation (2,000 passages, 300 queries)",
        "source_dataset": "SQuAD v2.0 Train Split (strictly disjoint articles from 1k Dev and 5k Sets) + 50 OOD queries",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frozen_before_execution": True,
        "random_seed": 202612,
        "overlap_with_1k_and_5k_articles": 0,
        "overlap_with_1k_and_5k_passages": 0,
        "corpus_statistics": {
            "total_passages": len(passages),
            "unique_articles": len({p["article_title"] for p in passages}),
            "sha256": _sha256_file(corpus_out),
        },
        "query_statistics": {
            "total_queries": len(all_queries),
            "answerable_queries": len(selected_ans),
            "adversarial_squad_unanswerable": len(selected_unans),
            "out_of_domain_unanswerable": len(ood_items),
            "sha256": _sha256_file(queries_out),
        },
    }
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return passages, all_queries, manifest


def evaluate_split(
    split_label: str,
    corpus: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    embeddings: List[List[float]],
    settings_threshold: float,
    min_dense: float,
    min_lex: float,
    rule_name: str,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        store = VectorStoreManager(persist_dir=Path(td), collection_name=f"eval_{split_label}", auto_migrate=False)
        store.add_passages_batch(
            ids=[c["passage_id"] for c in corpus],
            texts=[c["content"] for c in corpus],
            metadatas=[
                {
                    "chunk_id": c["passage_id"],
                    "passage_id": c["passage_id"],
                    "document_id": c["article_title"],
                    "filename": c["article_title"],
                    "chunk_index": 0,
                }
                for c in corpus
            ],
            embeddings=embeddings,
        )
        bm25_mgr = BM25Manager(vector_store=store)

        os.environ["SIMILARITY_SCORE_THRESHOLD"] = str(settings_threshold)
        os.environ["ABSTENTION_MIN_DENSE_SCORE"] = str(min_dense)
        os.environ["ABSTENTION_MIN_LEXICAL_OVERLAP"] = str(min_lex)
        reset_settings()

        # First measure un-gated ranking baselines (threshold=0.0) & gated application runs
        ans_total = 0
        ans_refused = 0
        ans_kept = 0
        ans_before_hit1 = 0
        ans_after_hit1 = 0
        ans_before_hit5 = 0
        ans_after_hit5 = 0
        mrr_before = []
        mrr_after = []
        ndcg5_before = []
        ndcg5_after = []

        adv_total = 0
        adv_abstained = 0
        ood_total = 0
        ood_abstained = 0
        latencies_ms: List[float] = []

        for q in queries:
            q_text = q["question"]
            is_unans = bool(q["is_unanswerable"])
            u_type = q.get("unanswerable_type", "adversarial_entity_matched" if is_unans else "answerable")
            gt_pid = q.get("ground_truth_passage_id")

            # Ungated ranking baseline
            ungated_chunks, _ = retrieve_with_breakdown(
                question=q_text, top_k=10, score_threshold=0.0, strategy="hybrid_rrf_rerank", store=store, bm25_mgr=bm25_mgr
            )
            # Application gated retrieval
            app_chunks, app_bd = retrieve_with_breakdown(
                question=q_text, top_k=4, score_threshold=settings_threshold, strategy="hybrid_rrf_rerank", store=store, bm25_mgr=bm25_mgr
            )
            latencies_ms.append(app_bd["total_ms"])
            abstained = len(app_chunks) == 0

            if is_unans:
                if u_type == "out_of_domain":
                    ood_total += 1
                    if abstained:
                        ood_abstained += 1
                else:
                    adv_total += 1
                    if abstained:
                        adv_abstained += 1
            else:
                ans_total += 1
                ug_ids = [c.chunk_id for c in ungated_chunks]
                ug_rel = [1.0 if pid == gt_pid else 0.0 for pid in ug_ids]
                ug_rank = (ug_rel.index(1.0) + 1) if 1.0 in ug_rel else None
                if ug_rank == 1:
                    ans_before_hit1 += 1
                if ug_rank is not None and ug_rank <= 5:
                    ans_before_hit5 += 1
                mrr_before.append((1.0 / ug_rank) if (ug_rank and ug_rank <= 10) else 0.0)
                ndcg5_before.append(_compute_ndcg5(ug_rel))

                if abstained:
                    ans_refused += 1
                    mrr_after.append(0.0)
                    ndcg5_after.append(0.0)
                else:
                    ans_kept += 1
                    ap_ids = [c.chunk_id for c in app_chunks]
                    ap_rel = [1.0 if pid == gt_pid else 0.0 for pid in ap_ids]
                    ap_rank = (ap_rel.index(1.0) + 1) if 1.0 in ap_rel else None
                    if ap_rank == 1:
                        ans_after_hit1 += 1
                    if ap_rank is not None and ap_rank <= 5:
                        ans_after_hit5 += 1
                    mrr_after.append((1.0 / ap_rank) if (ap_rank and ap_rank <= 10) else 0.0)
                    ndcg5_after.append(_compute_ndcg5(ap_rel))

        warm_lat = latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms
        total_unans = adv_total + ood_total
        total_unans_abs = adv_abstained + ood_abstained

        return {
            "split": split_label,
            "rule": rule_name,
            "threshold": settings_threshold,
            "min_dense": min_dense,
            "min_lex": min_lex,
            "answerable_n": ans_total,
            "answerable_kept": ans_kept,
            "answerable_false_refusals": ans_refused,
            "answerable_coverage": round(ans_kept / max(1, ans_total), 4),
            "answerable_false_refusal_rate": round(ans_refused / max(1, ans_total), 4),
            "p_at_1_before_abstention": round(ans_before_hit1 / max(1, ans_total), 4),
            "effective_p_at_1_after_abstention": round(ans_after_hit1 / max(1, ans_total), 4),
            "hit_at_5_before": round(ans_before_hit5 / max(1, ans_total), 4),
            "effective_hit_at_4_after_abstention": round(ans_after_hit5 / max(1, ans_total), 4),
            "mrr_before": round(float(np.mean(mrr_before)), 4),
            "effective_mrr_after_abstention": round(float(np.mean(mrr_after)), 4),
            "ndcg5_before": round(float(np.mean(ndcg5_before)), 4),
            "effective_ndcg4_after_abstention": round(float(np.mean(ndcg5_after)), 4),
            "adv_squad_unans_n": adv_total,
            "adv_squad_abstained": adv_abstained,
            "adv_squad_abstention_rate": round(adv_abstained / max(1, adv_total), 4),
            "ood_unans_n": ood_total,
            "ood_abstained": ood_abstained,
            "ood_abstention_rate": round(ood_abstained / max(1, ood_total), 4) if ood_total else None,
            "total_unans_n": total_unans,
            "total_unans_abstained": total_unans_abs,
            "combined_abstention_rate": round(total_unans_abs / max(1, total_unans), 4),
            "combined_acceptance_rate": round((total_unans - total_unans_abs) / max(1, total_unans), 4),
            "p50_latency_ms": round(float(np.percentile(warm_lat, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(warm_lat, 95)), 2),
        }


def main():
    reset_embeddings_cache()
    reset_settings()
    embed_model = get_embeddings_model()

    # 1. Build & freeze Fresh Disjoint Held-Out Set BEFORE evaluating
    fresh_corpus, fresh_queries, fresh_manifest = build_fresh_heldout_dataset()
    fresh_emb_path = DATA_DIR / "embeddings_fresh_2000.npy"
    if fresh_emb_path.exists():
        fresh_embs = np.load(fresh_emb_path).tolist()
    else:
        t0 = time.perf_counter()
        fresh_embs = embed_model.embed_documents([c["content"] for c in fresh_corpus])
        np.save(fresh_emb_path, np.array(fresh_embs, dtype=np.float32))
        print(f"[FRESH] Embedded {len(fresh_corpus)} disjoint passages in {time.perf_counter()-t0:.2f}s")

    c1k = json.loads((BASE_DIR / "corpus_1000.json").read_text(encoding="utf-8"))
    q1k = json.loads((BASE_DIR / "queries_100.json").read_text(encoding="utf-8"))
    e1k = np.load(DATA_DIR / "embeddings_1000.npy").tolist()

    c5k = json.loads((BASE_DIR / "corpus_5000.json").read_text(encoding="utf-8"))
    q5k = json.loads((BASE_DIR / "queries_600.json").read_text(encoding="utf-8"))
    e5k = np.load(DATA_DIR / "embeddings_5000.npy").tolist()

    rows = []
    # Evaluate Legacy (0.20, no combined floor) vs Selected Production Rule (0.05 + dense>=0.28 or lex>=0.20)
    configs = [
        ("legacy_thr_0.20", 0.20, 0.0, 0.0),
        ("calibrated_combined_0.05", 0.05, 0.28, 0.20),
    ]
    for label, thr, md, ml in configs:
        rows.append(evaluate_split("1k_dev", c1k, q1k, e1k, thr, md, ml, label))
        rows.append(evaluate_split("5k_regression_only", c5k, q5k, e5k, thr, md, ml, label))
        rows.append(evaluate_split("fresh_2k_disjoint_heldout", fresh_corpus, fresh_queries, fresh_embs, thr, md, ml, label))

    out_csv = BASE_DIR / "abstention_mechanism_evaluation.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("\n" + df.to_string(index=False))
    print(f"\n[SAVED] {out_csv}")


if __name__ == "__main__":
    main()
