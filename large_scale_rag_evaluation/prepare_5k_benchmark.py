"""Prepare 5,000-passage Held-Out Benchmark (500 answerable, 100 unanswerable) from SQuAD v2.0 Train Split.

Strictly verifies zero passage text overlap and zero question overlap with corpus_1000.json / queries_100.json.
"""

import json
import random
import hashlib
import urllib.request
from pathlib import Path
from collections import defaultdict

RANDOM_SEED = 1042
random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_SQUAD_PATH = DATA_DIR / "squad_v2_train.json"
TRAIN_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"

DEV_CORPUS_PATH = BASE_DIR / "corpus_1000.json"
DEV_QUERIES_PATH = BASE_DIR / "queries_100.json"

CORPUS_OUT_PATH = BASE_DIR / "corpus_5000.json"
QUERIES_OUT_PATH = BASE_DIR / "queries_600.json"
MANIFEST_OUT_PATH = BASE_DIR / "dataset_manifest_5k.json"


def download_train_set_if_needed() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not TRAIN_SQUAD_PATH.exists() or TRAIN_SQUAD_PATH.stat().st_size < 10_000_000:
        print(f"[DOWNLOAD] Downloading SQuAD v2.0 train set from {TRAIN_URL} (~42 MB)...")
        req = urllib.request.Request(TRAIN_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(TRAIN_SQUAD_PATH, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        print(f"[DOWNLOAD] Saved {TRAIN_SQUAD_PATH.stat().st_size} bytes to {TRAIN_SQUAD_PATH}")
    else:
        print(f"[DOWNLOAD] Existing train set found at {TRAIN_SQUAD_PATH}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    print("=" * 75)
    print("PREPARING 5,000-PASSAGE HELD-OUT BENCHMARK (500 ANSWERABLE + 100 UNANSWERABLE)")
    print("=" * 75)

    download_train_set_if_needed()

    with open(DEV_CORPUS_PATH, "r", encoding="utf-8") as f:
        dev_corpus = json.load(f)
    with open(DEV_QUERIES_PATH, "r", encoding="utf-8") as f:
        dev_queries = json.load(f)

    dev_passage_hashes = {c["content_hash"] for c in dev_corpus}
    dev_questions_lower = {q["question"].strip().lower() for q in dev_queries}

    with open(TRAIN_SQUAD_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    articles = raw_data.get("data", [])
    corpus = []
    seen_hashes = set(dev_passage_hashes)
    para_qa_candidates = []

    p_idx = 0
    for art in articles:
        title = art.get("title", "Unknown")
        for p in art.get("paragraphs", []):
            context = p.get("context", "").strip()
            if not context:
                continue
            h = sha256_text(context)
            if h in seen_hashes:
                continue

            seen_hashes.add(h)
            passage_id = f"squad5k_p_{p_idx:05d}"
            corpus.append({
                "passage_id": passage_id,
                "article_title": title,
                "content": context,
                "char_count": len(context),
                "word_count": len(context.split()),
                "content_hash": h,
            })

            for qa in p.get("qas", []):
                q_str = qa.get("question", "").strip()
                if q_str and q_str.lower() not in dev_questions_lower:
                    para_qa_candidates.append({
                        "raw_qa": qa,
                        "passage_id": passage_id,
                        "article_title": title,
                        "context": context,
                    })

            p_idx += 1
            if len(corpus) >= 5000:
                break
        if len(corpus) >= 5000:
            break

    assert len(corpus) == 5000, f"Expected 5000 passages, got {len(corpus)}"

    answerable_by_title = defaultdict(list)
    unanswerable_by_title = defaultdict(list)

    for item in para_qa_candidates:
        qa = item["raw_qa"]
        if not qa.get("is_impossible", False):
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

    # Round-robin sample 500 answerable queries across article titles
    titles = sorted(answerable_by_title.keys())
    for t in titles:
        random.shuffle(answerable_by_title[t])

    selected_answerables = []
    seen_q_texts = set(dev_questions_lower)
    idx = 0
    while len(selected_answerables) < 500 and idx < 20000:
        t = titles[idx % len(titles)]
        while answerable_by_title[t]:
            cand = answerable_by_title[t].pop(0)
            q_low = cand["question"].lower()
            if q_low not in seen_q_texts:
                seen_q_texts.add(q_low)
                selected_answerables.append(cand)
                break
        idx += 1
    assert len(selected_answerables) == 500, f"Expected 500 answerables, got {len(selected_answerables)}"

    # Select 100 unanswerable queries verifying absence of plausible answers in corpus
    corpus_all_text = " ".join(c["content"].lower() for c in corpus)
    unans_cands = []
    for t in sorted(unanswerable_by_title.keys()):
        random.shuffle(unanswerable_by_title[t])
        unans_cands.extend(unanswerable_by_title[t])

    selected_unanswerables = []
    for cand in unans_cands:
        if len(selected_unanswerables) >= 100:
            break
        if cand["question"].lower() in seen_q_texts:
            continue
        plausible = cand["plausible_answers"]
        if any(len(p) > 3 and p.lower() in corpus_all_text for p in plausible):
            continue
        seen_q_texts.add(cand["question"].lower())
        selected_unanswerables.append(cand)
    assert len(selected_unanswerables) == 100, f"Expected 100 unanswerables, got {len(selected_unanswerables)}"

    final_queries = []
    for i, q in enumerate(selected_answerables, start=1):
        final_queries.append({
            "query_id": f"q5k_eval_{i:04d}",
            "question": q["question"],
            "is_unanswerable": False,
            "ground_truth_passage_id": q["ground_truth_passage_id"],
            "article_title": q["article_title"],
            "ground_truth_answers": q["ground_truth_answers"],
            "raw_squad_id": q["raw_id"],
        })
    for i, q in enumerate(selected_unanswerables, start=len(selected_answerables) + 1):
        final_queries.append({
            "query_id": f"q5k_eval_{i:04d}",
            "question": q["question"],
            "is_unanswerable": True,
            "ground_truth_passage_id": None,
            "target_passage_id": q["target_passage_id"],
            "article_title": q["article_title"],
            "ground_truth_answers": [],
            "plausible_answers": q["plausible_answers"],
            "raw_squad_id": q["raw_id"],
        })

    # Verify zero overlap between dev 1k and held-out 5k
    corpus_5k_hashes = {c["content_hash"] for c in corpus}
    assert len(corpus_5k_hashes.intersection(dev_passage_hashes)) == 0
    q5k_texts = {q["question"].strip().lower() for q in final_queries}
    assert len(q5k_texts.intersection(dev_questions_lower)) == 0

    with open(CORPUS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)
    with open(QUERIES_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_queries, f, indent=2, ensure_ascii=False)

    manifest = {
        "benchmark_name": "Medium-Scale Held-Out RAG Benchmark (5,000 passages, 600 queries)",
        "source_dataset": "SQuAD v2.0 Train Split (disjoint from 1k Dev Split)",
        "source_url": TRAIN_URL,
        "license": "Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)",
        "random_seed": RANDOM_SEED,
        "overlap_with_1k_dev_passages": 0,
        "overlap_with_1k_dev_questions": 0,
        "corpus_statistics": {
            "total_passages": len(corpus),
            "unique_articles": len({c["article_title"] for c in corpus}),
            "sha256": sha256_text(CORPUS_OUT_PATH.read_text(encoding="utf-8")),
        },
        "query_statistics": {
            "total_queries": len(final_queries),
            "answerable_queries": len(selected_answerables),
            "unanswerable_queries": len(selected_unanswerables),
            "sha256": sha256_text(QUERIES_OUT_PATH.read_text(encoding="utf-8")),
        },
        "neural_models": {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimension": 384,
            "cross_encoder_model": "cross-encoder/ms-marco-TinyBERT-L-2-v2",
        },
    }
    with open(MANIFEST_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[DONE] Saved {len(corpus)} passages and {len(final_queries)} queries (0 overlap with 1k dev set).")


if __name__ == "__main__":
    main()
