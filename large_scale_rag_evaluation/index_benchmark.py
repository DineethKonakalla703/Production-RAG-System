"""Unified Benchmark Corpus Indexing & Resource Profiling.

Uses the application's actual shared services:
1. app.services.embeddings.get_embeddings_model (all-MiniLM-L6-v2, 384-d)
2. app.services.vector_store.VectorStoreManager (ChromaDB persistent HNSW cosine space)
3. app.services.hybrid_retrieval.BM25Manager (synchronized BM25Okapi index)

Supports:
- --scale small      (1,000 unique passages from SQuAD v2.0 dev)
- --scale medium_5k  (5,000 unique passages from SQuAD v2.0 train)
"""

import os
import sys
import csv
import time
import json
import argparse
import platform
import ctypes
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.embeddings import get_embeddings_model
from app.services.vector_store import VectorStoreManager
from app.services.hybrid_retrieval import BM25Manager

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

SCALE_CONFIGS = {
    "small": {
        "label": "Small (1k)",
        "corpus_path": BASE_DIR / "corpus_1000.json",
        "chroma_dir": BASE_DIR / "chroma_db",
        "collection_name": "squad_small_1000",
        "embeddings_cache": DATA_DIR / "embeddings_1000.npy",
        "bm25_cache": DATA_DIR / "bm25_1000.pkl",
        "stats_csv": BASE_DIR / "ingestion_statistics.csv",
    },
    "medium_5k": {
        "label": "Medium (5k)",
        "corpus_path": BASE_DIR / "corpus_5000.json",
        "chroma_dir": BASE_DIR / "chroma_db_5k",
        "collection_name": "squad_medium_5000",
        "embeddings_cache": DATA_DIR / "embeddings_5000.npy",
        "bm25_cache": DATA_DIR / "bm25_5000.pkl",
        "stats_csv": BASE_DIR / "ingestion_statistics_5k.csv",
    },
}


def get_memory_stats_mb() -> dict:
    """Portable cross-platform memory usage helper (Windows, Linux, macOS)."""
    avail_mb = 0.0
    rss_mb = 0.0

    if sys.platform == "win32":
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

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        avail_mb = stat.ullAvailPhys / (1024 * 1024)

        try:
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                rss_mb = pmc.WorkingSetSize / (1024 * 1024)
        except Exception:
            rss_mb = 0.0
    else:
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            rss_mb = (ru.ru_maxrss / (1024 * 1024)) if sys.platform == "darwin" else (ru.ru_maxrss / 1024.0)
        except Exception:
            pass
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_mb = float(line.split()[1]) / 1024.0
                    break

    return {"available_ram_mb": round(avail_mb, 2), "process_rss_mb": round(rss_mb, 2)}


def get_dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.glob("**/*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def main():
    parser = argparse.ArgumentParser(description="Index SQuAD benchmark using unified app retrieval services.")
    parser.add_argument("--scale", choices=list(SCALE_CONFIGS.keys()), default="small")
    args = parser.parse_args()

    cfg = SCALE_CONFIGS[args.scale]
    settings = get_settings()

    if settings.EMBEDDING_PROVIDER != "sentence-transformers":
        raise RuntimeError(
            f"Benchmark requires real learned embeddings ('sentence-transformers'), got '{settings.EMBEDDING_PROVIDER}'."
        )

    print("=" * 75)
    print(f"UNIFIED RAG BENCHMARK INDEXING: {cfg['label']} ({cfg['collection_name']})")
    print(f"Host: {platform.platform()} | CPUs: {os.cpu_count()}")
    print("=" * 75)

    mem_start = get_memory_stats_mb()
    print(f"[SYS] Initial Process RSS: {mem_start['process_rss_mb']:.1f} MB | Avail RAM: {mem_start['available_ram_mb']:.1f} MB")

    with open(cfg["corpus_path"], "r", encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"[CORPUS] Loaded {len(corpus)} passages from {cfg['corpus_path']}")

    texts = [c["content"] for c in corpus]
    passage_ids = [c["passage_id"] for c in corpus]
    metadatas = [
        {
            "chunk_id": c["passage_id"],
            "passage_id": c["passage_id"],
            "document_id": c["article_title"],
            "filename": c["article_title"],
            "article_title": c["article_title"],
            "chunk_index": 0,
            "char_count": c["char_count"],
            "word_count": c["word_count"],
            "content_hash": c["content_hash"],
        }
        for c in corpus
    ]

    # 1. Unified Embedding Model (app.services.embeddings)
    t_load0 = time.perf_counter()
    embed_model = get_embeddings_model()
    model_load_s = round(time.perf_counter() - t_load0, 3)

    t_emb0 = time.perf_counter()
    embeddings = embed_model.embed_documents(texts)
    embedding_duration_s = round(time.perf_counter() - t_emb0, 3)
    embedding_throughput = round(len(texts) / max(embedding_duration_s, 0.001), 2)
    emb_dim = len(embeddings[0]) if embeddings else 0
    if emb_dim != 384:
        raise RuntimeError(f"Expected 384-d MiniLM embeddings, got {emb_dim}-d.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cfg["embeddings_cache"], np.array(embeddings, dtype=np.float32))

    # 2. Unified VectorStoreManager (app.services.vector_store)
    store = VectorStoreManager(
        persist_dir=cfg["chroma_dir"],
        collection_name=cfg["collection_name"],
        auto_migrate=False,
        reset_on_init=True,
    )
    store.reset_collection()

    t_idx0 = time.perf_counter()
    indexed_count = store.add_passages_batch(
        ids=passage_ids,
        texts=texts,
        metadatas=metadatas,
        embeddings=embeddings,
        batch_size=200,
    )
    chroma_indexing_s = round(time.perf_counter() - t_idx0, 3)
    assert indexed_count == len(corpus), f"Indexed mismatch: {indexed_count} vs {len(corpus)}"

    chroma_disk_mb = get_dir_size_mb(cfg["chroma_dir"])

    # 3. Unified BM25Manager (app.services.hybrid_retrieval)
    t_bm250 = time.perf_counter()
    bm25_mgr = BM25Manager(vector_store=store)
    bm25_build_s = round(time.perf_counter() - t_bm250, 3)
    bm25_mgr.save_cache(cfg["bm25_cache"])

    mem_end = get_memory_stats_mb()
    rss_delta_mb = round(max(0.0, mem_end["process_rss_mb"] - mem_start["process_rss_mb"]), 2)
    total_indexing_s = round(embedding_duration_s + chroma_indexing_s + bm25_build_s, 3)

    print(f"[EMBED] {settings.EMBEDDING_MODEL} ({emb_dim}d): {embedding_duration_s}s ({embedding_throughput} p/s)")
    print(f"[CHROMA] Indexed {indexed_count} chunks in {chroma_indexing_s}s | Disk: {chroma_disk_mb} MB")
    print(f"[BM25] Unified BM25Manager built in {bm25_build_s}s | Process RSS: {mem_end['process_rss_mb']} MB (+{rss_delta_mb} MB)")

    with open(cfg["stats_csv"], "w", newline="", encoding="utf-8") as f:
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
            "process_rss_mb",
            "rss_delta_mb",
            "os_platform",
        ])
        writer.writerow([
            cfg["label"],
            len(corpus),
            settings.EMBEDDING_MODEL,
            emb_dim,
            model_load_s,
            embedding_duration_s,
            embedding_throughput,
            chroma_indexing_s,
            bm25_build_s,
            total_indexing_s,
            chroma_disk_mb,
            mem_end["process_rss_mb"],
            rss_delta_mb,
            platform.platform(),
        ])
    print(f"[STATS] Saved to {cfg['stats_csv']}")


if __name__ == "__main__":
    main()
