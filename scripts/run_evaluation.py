"""CLI script to execute the RAG evaluation benchmark directly from the terminal."""

import sys
import os
import argparse
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.services.vector_store import get_vector_store_manager
from app.services.ingestion import ingest_document_content
from app.services.evaluation import run_evaluation


def ensure_sample_documents_ingested():
    """Ensure baseline test documents are indexed if vector store is empty."""
    store = get_vector_store_manager()
    if store.count_chunks() < 10:
        print("[INFO] Indexing full baseline evaluation documents (Architecture, Incident Playbook, API Security)...")
        sample_files = [
            Path("data/sample_documents/acme_platform_architecture.md"),
            Path("data/sample_documents/incident_response_playbook.txt"),
            Path("data/sample_documents/api_security_standards.md"),
        ]
        for p in sample_files:
            if p.exists():
                with open(p, "rb") as f:
                    content = f.read()
                resp = ingest_document_content(content, p.name)
                print(f"  Indexed: {resp.filename} ({resp.total_chunks} chunks)")


def main():
    parser = argparse.ArgumentParser(description="Run Production RAG Evaluation Benchmark")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to evaluation dataset JSON file (defaults to data/evaluation/dataset.json)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of retrieved chunks per query (default: 4)",
    )
    args = parser.parse_args()

    print("=====================================================================")
    print("      Production RAG System — Advanced Evaluation Benchmark Suite    ")
    print("=====================================================================")

    ensure_sample_documents_ingested()

    print(f"\n[INFO] Running evaluation harness across ground-truth dataset with top_k={args.top_k}...")
    result = run_evaluation(dataset_path=args.dataset, top_k=args.top_k)

    m = result.summary_metrics

    print("\n---------------------------------------------------------------------")
    print(f"Benchmark Run ID: {result.run_id} (Mode: {result.evaluation_mode})")
    print(f"Models: LLM={result.llm_provider}/{result.llm_model} | Embed={result.embedding_model}")
    print(f"Total Test Cases: {result.total_examples} (Passed: {result.successful_examples}, Failed: {result.failed_examples})")
    print("---------------------------------------------------------------------")
    print("1. RETRIEVAL PERFORMANCE (BM25 + MiniLM Dense RRF + TinyBERT):")
    print(f"  • Precision@k (Doc/Passage):       {m.precision_at_k:.2%}")
    print(f"  • Recall@k (Doc/Passage Hit):      {m.recall_at_k:.2%}")
    print(f"  • Mean Reciprocal Rank (MRR):      {m.mrr:.4f}")
    print("\n2. DUAL SCORING (Exact Match vs Open-Ended Scorer):")
    print(f"  • Exact Match (Factual):           {m.avg_exact_match:.2%}")
    print(f"  • Open-Ended Score:                {m.avg_open_ended_score:.2%}")
    print("\n3. CUSTOM LEXICAL HEURISTIC SCORECARD (Not External RAGAS Library):")
    print(f"  • Heuristic Faithfulness:          {m.heuristic_faithfulness:.2%}")
    print(f"  • Heuristic Answer Relevance:      {m.heuristic_answer_relevance:.2%}")
    print(f"  • Heuristic Context Precision:     {m.heuristic_context_precision:.2%}")
    print(f"  • Heuristic Context Recall:        {m.heuristic_context_recall:.2%}")
    print("\n4. GROUNDEDNESS & REFUSAL INTEGRITY:")
    print(f"  • Groundedness Score:              {m.groundedness_score:.2%}")
    print(f"  • Relevance Score:                 {m.relevance_score:.2%}")
    print(f"  • Citation Correctness:            {m.citation_correctness:.2%}")
    print(f"  • Insufficient-Context Accuracy:   {m.insufficient_context_accuracy:.2%}")
    print("\n5. LATENCY & RELIABILITY:")
    print(f"  • Avg Retrieval Latency:           {m.avg_retrieval_ms:.2f} ms")
    print(f"  • Avg Generation Latency:          {m.avg_generation_ms:.2f} ms")
    print(f"  • Avg Total Latency:               {m.avg_total_ms:.2f} ms")
    print(f"  • Error Rate:                      {m.error_rate:.2%}")
    print("=====================================================================")
    print(f"[SUCCESS] Results persisted to data/evaluation/results/{result.run_id}.json\n")


if __name__ == "__main__":
    main()
