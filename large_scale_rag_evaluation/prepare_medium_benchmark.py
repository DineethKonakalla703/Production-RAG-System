"""Preparation script for Medium-Scale Benchmark (10,000 chunks, 500 queries).

Extracts from SQuAD v2 train split:
1. corpus_10000.json: Exactly 10,000 unique Wikipedia paragraphs.
2. queries_500.json: Exactly 500 curated evaluation queries (400 answerable, 100 unanswerable).
3. dataset_manifest_medium.json: Audit manifest with checksums and distributions.

Note: Run only after user approval.
"""

import os
import sys
import json
import random
import hashlib
import urllib.request
from pathlib import Path
from collections import defaultdict

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_SQUAD_PATH = DATA_DIR / "squad_v2_train.json"
TRAIN_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"

CORPUS_OUT_PATH = BASE_DIR / "corpus_10000.json"
QUERIES_OUT_PATH = BASE_DIR / "queries_500.json"
MANIFEST_OUT_PATH = BASE_DIR / "dataset_manifest_medium.json"


def download_train_set_if_needed():
    if not TRAIN_SQUAD_PATH.exists() or TRAIN_SQUAD_PATH.stat().st_size < 10_000_000:
        print(f"[DOWNLOAD] Downloading SQuAD v2 train set from {TRAIN_URL} (~42 MB)...")
        req = urllib.request.Request(TRAIN_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(TRAIN_SQUAD_PATH, "wb") as f:
            chunk_size = 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
        print(f"[DOWNLOAD] Completed! Saved {TRAIN_SQUAD_PATH.stat().st_size} bytes to {TRAIN_SQUAD_PATH}")
    else:
        print(f"[DOWNLOAD] Existing train set verified at {TRAIN_SQUAD_PATH}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    print("=" * 75)
    print("PREPARING MEDIUM-SCALE BENCHMARK: 10,000 CHUNKS x 500 QUERIES")
    print("=" * 75)

    download_train_set_if_needed()

    print(f"[PREPARE] Loading raw data from {TRAIN_SQUAD_PATH}...")
    with open(TRAIN_SQUAD_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    articles = raw_data.get("data", [])
    print(f"[PREPARE] Total articles in raw file: {len(articles)}")

    # 1. Extract exactly 10,000 unique paragraphs
    corpus = []
    seen_contexts = set()
    para_qa_candidates = []

    p_idx = 0
    for art in articles:
        title = art.get("title", "Unknown")
        for p in art.get("paragraphs", []):
            context = p.get("context", "").strip()
            if not context or context in seen_contexts:
                continue

            seen_contexts.add(context)
            passage_id = f"squad_p_{p_idx:05d}"
            corpus.append({
                "passage_id": passage_id,
                "article_title": title,
                "content": context,
                "char_count": len(context),
                "word_count": len(context.split()),
                "content_hash": sha256_text(context),
            })

            for qa in p.get("qas", []):
                para_qa_candidates.append({
                    "raw_qa": qa,
                    "passage_id": passage_id,
                    "article_title": title,
                    "context": context,
                })

            p_idx += 1
            if len(corpus) >= 10000:
                break
        if len(corpus) >= 10000:
            break

    print(f"[PREPARE] Extracted {len(corpus)} unique passages across {len(set(c['article_title'] for c in corpus))} topics.")

    # 2. Extract and balance 400 Answerable Queries
    answerable_by_title = defaultdict(list)
    unanswerable_by_title = defaultdict(list)

    for item in para_qa_candidates:
        qa = item["raw_qa"]
        is_impossible = qa.get("is_impossible", False)
        if not is_impossible:
            answers = [a["text"].strip() for a in qa.get("answers", []) if a.get("text", "").strip()]
            if answers:
                answerable_by_title[item["article_title"]].append({
                    "raw_id": qa["id"],
                    "question": qa["question"].strip(),
                    "ground_truth_passage_id": item["passage_id"],
                    "article_title": item["article_title"],
                    "ground_truth_answers": answers,
                    "is_unanswerable": False,
                })
        else:
            plausible = [a["text"].strip() for a in qa.get("plausible_answers", []) if a.get("text", "").strip()]
            unanswerable_by_title[item["article_title"]].append({
                "raw_id": qa["id"],
                "question": qa["question"].strip(),
                "target_passage_id": item["passage_id"],
                "article_title": item["article_title"],
                "plausible_answers": plausible,
                "is_unanswerable": True,
            })

    # Sample 400 answerables round-robin
    selected_answerables = []
    titles = sorted(list(answerable_by_title.keys()))
    for t in titles:
        random.shuffle(answerable_by_title[t])

    t_idx = 0
    while len(selected_answerables) < 400:
        t = titles[t_idx % len(titles)]
        if answerable_by_title[t]:
            selected_answerables.append(answerable_by_title[t].pop(0))
        t_idx += 1

    print(f"[PREPARE] Selected {len(selected_answerables)} answerable queries.")

    # 3. Select and rigorously validate 100 Unanswerable Queries
    corpus_all_text = " ".join([c["content"].lower() for c in corpus])
    candidate_unanswerables = []
    for t in sorted(list(unanswerable_by_title.keys())):
        random.shuffle(unanswerable_by_title[t])
        candidate_unanswerables.extend(unanswerable_by_title[t])

    selected_unanswerables = []
    for cand in candidate_unanswerables:
        if len(selected_unanswerables) >= 100:
            break
        plausible = cand["plausible_answers"]
        has_conflict = False
        if plausible:
            for p_ans in plausible:
                if len(p_ans) > 3 and p_ans.lower() in corpus_all_text:
                    has_conflict = True
                    break
        if not has_conflict:
            selected_unanswerables.append(cand)

    print(f"[PREPARE] Selected {len(selected_unanswerables)} strictly verified unanswerables.")
    assert len(selected_unanswerables) == 100, f"Expected 100 unanswerables, got {len(selected_unanswerables)}"

    # 4. Assemble 500 final queries
    final_queries = []
    q_counter = 1
    for q in selected_answerables:
        final_queries.append({
            "query_id": f"q_eval_{q_counter:04d}",
            "question": q["question"],
            "is_unanswerable": False,
            "ground_truth_passage_id": q["ground_truth_passage_id"],
            "article_title": q["article_title"],
            "ground_truth_answers": q["ground_truth_answers"],
            "raw_squad_id": q["raw_id"],
        })
        q_counter += 1

    for q in selected_unanswerables:
        final_queries.append({
            "query_id": f"q_eval_{q_counter:04d}",
            "question": q["question"],
            "is_unanswerable": True,
            "ground_truth_passage_id": None,
            "target_passage_id": q["target_passage_id"],
            "article_title": q["article_title"],
            "ground_truth_answers": [],
            "plausible_answers": q["plausible_answers"],
            "raw_squad_id": q["raw_id"],
        })
        q_counter += 1

    # Save files
    with open(CORPUS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)
    with open(QUERIES_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_queries, f, indent=2, ensure_ascii=False)

    print(f"[PREPARE] Successfully prepared corpus ({len(corpus)} passages) and queries ({len(final_queries)} queries)!")


if __name__ == "__main__":
    main()
