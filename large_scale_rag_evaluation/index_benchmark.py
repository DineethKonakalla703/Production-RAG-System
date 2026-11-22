"""Index Small-Scale Benchmark Corpus (1,000 passages).

Performs:
1. Neural embedding generation via sentence-transformers/all-MiniLM-L6-v2 (dim=384).
2. ChromaDB indexing into isolated persistent storage at large_scale_rag_evaluation/chroma_db/.
3. BM25 index construction and serialization.
4. Comprehensive resource tracking (RAM, CPU, latency, throughput, storage).
5. Output of ingestion_statistics.csv.
"""

import os
import sys
import time
import json
import pickle
import ctypes
import hashlib
import numpy as np
from pathlib import Path

# Offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
import chromadb
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "corpus_1000.json"
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
EMBEDDINGS_CACHE_PATH = DATA_DIR / "embeddings_1000.npy"
BM25_CACHE_PATH = DATA_DIR / "bm25_1000.pkl"
STATS_CSV_PATH = BASE_DIR / "ingestion_statistics.csv"


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_avail_ram_mb() -> float:
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullAvailPhys / (1024 * 1024)


def get_dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.glob("**/*"):
        if p.is_file():
            total += p.stat().st_size
    return round(total / (1024 * 1024), 2)


def tokenize_for_bm25(text: str):
    import re
    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]


def main():
    print("=" * 70)
    print("LARGE-SCALE RAG BENCHMARK: 1,000-CHUNK INDEXING & RESOURCE PROFILING")
    print("=" * 70)

    initial_ram_mb = get_avail_ram_mb()
    print(f"[SYS] Initial Available RAM: {initial_ram_mb:.1f} MB")

    # 1. Load Corpus
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"[CORPUS] Loaded {len(corpus)} passages from {CORPUS_PATH}")

    texts = [c["content"] for c in corpus]
    passage_ids = [c["passage_id"] for c in corpus]
    metadatas = [
        {
            "passage_id": c["passage_id"],
            "article_title": c["article_title"],
            "char_count": c["char_count"],
            "word_count": c["word_count"],
            "content_hash": c["content_hash"],
        }
        for c in corpus
    ]

    # 2. Neural Embedding Generation
    print("[EMBED] Loading SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')...")
    t_load_start = time.perf_counter()
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    model_load_s = round(time.perf_counter() - t_load_start, 3)
    print(f"[EMBED] Model loaded in {model_load_s}s. Dimensionality: 384")

    print(f"[EMBED] Generating dense embeddings for {len(texts)} passages (batch_size=64)...")
    t_emb_start = time.perf_counter()
    embeddings = embed_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embedding_duration_s = round(time.perf_counter() - t_emb_start, 3)
    embedding_throughput = round(len(texts) / embedding_duration_s, 2)
    print(f"[EMBED] Completed in {embedding_duration_s}s ({embedding_throughput} passages/sec)")
    print(f"[EMBED] Embeddings matrix shape: {embeddings.shape}")

    # Cache precomputed embeddings
    np.save(EMBEDDINGS_CACHE_PATH, embeddings)
    print(f"[CACHE] Saved raw embeddings to {EMBEDDINGS_CACHE_PATH}")

    # 3. ChromaDB Indexing
    print(f"[CHROMA] Initializing ChromaDB PersistentClient at {CHROMA_DIR}...")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection if exists
    try:
        client.delete_collection(name="squad_small_1000")
    except Exception:
        pass

    collection = client.create_collection(
        name="squad_small_1000",
        metadata={"hnsw:space": "cosine"},
    )

    print("[CHROMA] Indexing 1,000 passages in batches into ChromaDB HNSW index...")
    t_idx_start = time.perf_counter()
    batch_size = 200
    for i in range(0, len(texts), batch_size):
        b_ids = passage_ids[i : i + batch_size]
        b_embeddings = embeddings[i : i + batch_size].tolist()
        b_docs = texts[i : i + batch_size]
        b_metas = metadatas[i : i + batch_size]
        collection.add(
            ids=b_ids,
            embeddings=b_embeddings,
            documents=b_docs,
            metadatas=b_metas,
        )
    chroma_indexing_s = round(time.perf_counter() - t_idx_start, 3)
    indexed_count = collection.count()
    print(f"[CHROMA] Verified indexed chunk count: {indexed_count} (in {chroma_indexing_s}s)")

    chroma_disk_mb = get_dir_size_mb(CHROMA_DIR)
    print(f"[STORAGE] ChromaDB directory size on disk: {chroma_disk_mb} MB")

    # 4. BM25 Lexical Index Construction
    print("[BM25] Tokenizing corpus and building BM25Okapi lexical index...")
    t_bm25_start = time.perf_counter()
    tokenized_corpus = [tokenize_for_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_build_s = round(time.perf_counter() - t_bm25_start, 3)
    print(f"[BM25] BM25Okapi index built in {bm25_build_s}s.")

    # Cache BM25
    with open(BM25_CACHE_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "passage_ids": passage_ids}, f)
    print(f"[CACHE] Serialized BM25 index to {BM25_CACHE_PATH}")

    # 5. Resource Profiling Summary
    final_ram_mb = get_avail_ram_mb()
    ram_consumed_mb = round(max(0.0, initial_ram_mb - final_ram_mb), 2)
    total_indexing_s = round(embedding_duration_s + chroma_indexing_s + bm25_build_s, 3)

    print("\n" + "=" * 70)
    print("INGESTION & RESOURCE PROFILE SUMMARY")
    print("=" * 70)
    print(f"Total Passages Indexed:       {len(corpus):,}")
    print(f"Embedding Model:              sentence-transformers/all-MiniLM-L6-v2")
    print(f"Embedding Dimension:          384")
    print(f"Embedding Generation Time:    {embedding_duration_s} s")
    print(f"Embedding Throughput:         {embedding_throughput} passages/s")
    print(f"ChromaDB Indexing Time:       {chroma_indexing_s} s")
    print(f"BM25 Build Time:              {bm25_build_s} s")
    print(f"Total Pipeline Indexing Time: {total_indexing_s} s")
    print(f"ChromaDB On-Disk Footprint:   {chroma_disk_mb} MB")
    print(f"Estimated RAM Consumed:       {ram_consumed_mb} MB")
    print("=" * 70)

    # 6. Save ingestion_statistics.csv
    import csv
    with open(STATS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "corpus_scale",
            "indexed_chunks",
            "embedding_model",
            "embedding_dim",
            "model_load_time_s",
            "embedding_time_s",
            "embedding_throughput_pps",
            "chroma_indexing_time_s",
            "bm25_build_time_s",
            "total_indexing_time_s",
            "chroma_disk_mb",
            "ram_consumed_mb",
        ])
        writer.writerow([
            "Small (1k)",
            len(corpus),
            "all-MiniLM-L6-v2",
            384,
            model_load_s,
            embedding_duration_s,
            embedding_throughput,
            chroma_indexing_s,
            bm25_build_s,
            total_indexing_s,
            chroma_disk_mb,
            ram_consumed_mb,
        ])
    print(f"[STATS] Saved official ingestion report to {STATS_CSV_PATH}")


if __name__ == "__main__":
    main()
