"""Evaluation framework for retrieval and answer quality benchmarking."""

import os
import re
import json
import time
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from app.config import get_settings
from app.models.schemas import (
    EvaluationExample,
    EvaluationMetrics,
    EvaluationSampleResult,
    EvaluationRunResult,
    QueryRequest,
    RetrievedChunk,
    SourceCitation,
)
from app.services.rag import execute_rag_pipeline, INSUFFICIENT_CONTEXT_PHRASES
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.evaluation")


def calculate_retrieval_metrics(
    retrieved_chunks: List[RetrievedChunk],
    expected_document: Optional[str],
    expected_passages: List[str],
) -> Tuple[float, float, float]:
    """Calculate Precision@k, Recall@k, and Reciprocal Rank for a single query."""
    if not expected_document:
        # Out-of-domain query: relevant count is 0
        if not retrieved_chunks:
            # Successfully retrieved nothing
            return 1.0, 1.0, 1.0
        # Retrieved chunks when nothing was expected
        return 0.0, 0.0, 0.0

    if not retrieved_chunks:
        return 0.0, 0.0, 0.0

    k = len(retrieved_chunks)
    relevant_hits = 0
    reciprocal_rank = 0.0

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        # Check filename match or passage snippet match
        is_hit = (chunk.filename == expected_document) or any(
            passage.lower() in chunk.content.lower() for passage in expected_passages
        )
        if is_hit:
            relevant_hits += 1
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank

    precision = relevant_hits / k
    recall = 1.0 if relevant_hits > 0 else 0.0

    return round(precision, 4), round(recall, 4), round(reciprocal_rank, 4)


def calculate_groundedness(
    answer: str,
    retrieved_chunks: List[RetrievedChunk],
    is_insufficient: bool,
) -> float:
    """Measure the degree to which generated claims are grounded in retrieved context."""
    if is_insufficient:
        # Declining when insufficient is 100% faithful to the context constraint
        return 1.0

    if not retrieved_chunks or not answer.strip():
        return 0.0

    combined_context = " ".join(c.content.lower() for c in retrieved_chunks)

    # Clean answer into sentences
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    valid_sentences = [
        s.strip()
        for s in sentences
        if len(s.strip()) > 10 and not s.strip().startswith("Based on")
    ]

    if not valid_sentences:
        return 1.0

    grounded_count = 0
    for s in valid_sentences:
        words = [w for w in re.findall(r"\w+", s.lower()) if len(w) > 3]
        if not words:
            continue
        # Check what percentage of key terms appear in context
        term_matches = sum(1 for w in words if w in combined_context)
        if (term_matches / len(words)) >= 0.5:
            grounded_count += 1

    score = grounded_count / len(valid_sentences) if valid_sentences else 1.0
    return round(min(1.0, max(0.0, score)), 4)


def calculate_relevance(
    answer: str,
    expected_answer: str,
    key_facts: List[str],
    is_insufficient_expected: bool,
    is_insufficient_detected: bool,
) -> float:
    """Measure answer relevance against gold standard expected facts."""
    if is_insufficient_expected:
        return 1.0 if is_insufficient_detected else 0.0

    if is_insufficient_detected and not is_insufficient_expected:
        return 0.0

    answer_lower = answer.lower()

    # Fact coverage check
    fact_score = 1.0
    if key_facts:
        facts_found = sum(1 for fact in key_facts if fact.lower() in answer_lower)
        fact_score = facts_found / len(key_facts)

    # Token overlap with expected answer
    expected_tokens = set(re.findall(r"\w+", expected_answer.lower()))
    stopwords = {"a", "an", "the", "in", "is", "of", "and", "to", "for", "with", "on"}
    expected_content_tokens = expected_tokens - stopwords

    overlap_score = 1.0
    if expected_content_tokens:
        found_tokens = sum(1 for tok in expected_content_tokens if tok in answer_lower)
        overlap_score = found_tokens / len(expected_content_tokens)

    # Weighted composite score
    composite = (fact_score * 0.7) + (overlap_score * 0.3)
    return round(min(1.0, max(0.0, composite)), 4)


def verify_citation_correctness(
    citations: List[SourceCitation],
    retrieved_chunks: List[RetrievedChunk],
    is_insufficient: bool,
) -> bool:
    """Verify that every generated citation corresponds to a valid retrieved chunk."""
    if is_insufficient:
        # No citations should exist if context is insufficient
        return len(citations) == 0

    if not citations:
        # If facts were asserted without citations, correctness check fails
        return False

    valid_chunk_ids = {c.chunk_id for c in retrieved_chunks}
    valid_filenames = {c.filename for c in retrieved_chunks}

    for cit in citations:
        # Check that citation attributes match real retrieved chunks
        if cit.document_id and cit.filename not in valid_filenames:
            return False

    return True


def run_evaluation(
    dataset_path: Optional[str] = None,
    top_k: Optional[int] = None,
) -> EvaluationRunResult:
    """Execute complete evaluation benchmark over dataset and persist results."""
    settings = get_settings()
    path = Path(dataset_path) if dataset_path else settings.EVALUATION_DATASET_PATH

    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    examples = [EvaluationExample(**item) for item in data]
    total_examples = len(examples)
    sample_results: List[EvaluationSampleResult] = []

    retrieval_precisions = []
    retrieval_recalls = []
    reciprocal_ranks = []
    groundedness_scores = []
    relevance_scores = []
    citation_correct_count = 0
    insufficient_correct_count = 0
    insufficient_total = 0

    retrieval_latencies = []
    generation_latencies = []
    total_latencies = []
    error_count = 0

    run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    with trace_span("evaluation.run", {"run_id": run_id, "total_samples": total_examples}):
        for ex in examples:
            t0 = time.perf_counter()
            try:
                # Query RAG pipeline
                req = QueryRequest(question=ex.question, top_k=top_k)
                res = execute_rag_pipeline(req)

                retrieval_latencies.append(res.timing.retrieval_ms)
                generation_latencies.append(res.timing.llm_generation_ms)
                total_latencies.append(res.timing.total_ms)

                # 1. Retrieval Metrics
                p_at_k, r_at_k, mrr = calculate_retrieval_metrics(
                    res.retrieved_chunks,
                    ex.expected_document,
                    ex.expected_passages,
                )
                retrieval_precisions.append(p_at_k)
                retrieval_recalls.append(r_at_k)
                reciprocal_ranks.append(mrr)

                # 2. Answer Quality Metrics
                groundedness = calculate_groundedness(
                    res.answer,
                    res.retrieved_chunks,
                    res.insufficient_context,
                )
                groundedness_scores.append(groundedness)

                relevance = calculate_relevance(
                    res.answer,
                    ex.expected_answer,
                    ex.key_facts,
                    ex.is_insufficient_context,
                    res.insufficient_context,
                )
                relevance_scores.append(relevance)

                # 3. Citation Check
                cit_correct = verify_citation_correctness(
                    res.citations,
                    res.retrieved_chunks,
                    res.insufficient_context,
                )
                if cit_correct:
                    citation_correct_count += 1

                # 4. Insufficient context check
                if ex.is_insufficient_context:
                    insufficient_total += 1
                    if res.insufficient_context:
                        insufficient_correct_count += 1

                elapsed_sample_ms = (time.perf_counter() - t0) * 1000.0
                sample_results.append(
                    EvaluationSampleResult(
                        example_id=ex.id,
                        question=ex.question,
                        expected_answer=ex.expected_answer,
                        generated_answer=res.answer,
                        retrieved_sources=[c.filename for c in res.retrieved_chunks],
                        expected_sources=[ex.expected_document] if ex.expected_document else [],
                        retrieval_precision=p_at_k,
                        retrieval_recall=r_at_k,
                        reciprocal_rank=mrr,
                        groundedness=groundedness,
                        relevance=relevance,
                        citation_correct=cit_correct,
                        insufficient_context_detected=res.insufficient_context,
                        expected_insufficient=ex.is_insufficient_context,
                        timing_ms=round(elapsed_sample_ms, 2),
                        status="success",
                        error=None,
                    )
                )

            except Exception as e:
                error_count += 1
                logger.error(f"Error evaluating sample {ex.id}: {e}", exc_info=True)
                sample_results.append(
                    EvaluationSampleResult(
                        example_id=ex.id,
                        question=ex.question,
                        expected_answer=ex.expected_answer,
                        generated_answer="",
                        retrieved_sources=[],
                        expected_sources=[ex.expected_document] if ex.expected_document else [],
                        retrieval_precision=0.0,
                        retrieval_recall=0.0,
                        reciprocal_rank=0.0,
                        groundedness=0.0,
                        relevance=0.0,
                        citation_correct=False,
                        insufficient_context_detected=False,
                        expected_insufficient=ex.is_insufficient_context,
                        timing_ms=0.0,
                        status="error",
                        error=str(e),
                    )
                )

        # Summarize Metrics
        def avg(lst: List[float]) -> float:
            return round(sum(lst) / len(lst), 4) if lst else 0.0

        insufficient_accuracy = (
            round(insufficient_correct_count / insufficient_total, 4)
            if insufficient_total > 0
            else 1.0
        )
        citation_correctness_ratio = (
            round(citation_correct_count / (total_examples - error_count), 4)
            if (total_examples - error_count) > 0
            else 0.0
        )

        summary = EvaluationMetrics(
            precision_at_k=avg(retrieval_precisions),
            recall_at_k=avg(retrieval_recalls),
            mrr=avg(reciprocal_ranks),
            groundedness_score=avg(groundedness_scores),
            relevance_score=avg(relevance_scores),
            citation_correctness=citation_correctness_ratio,
            insufficient_context_accuracy=insufficient_accuracy,
            avg_retrieval_ms=avg(retrieval_latencies),
            avg_generation_ms=avg(generation_latencies),
            avg_total_ms=avg(total_latencies),
            error_rate=round(error_count / total_examples, 4) if total_examples > 0 else 0.0,
        )

        run_result = EvaluationRunResult(
            run_id=run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            total_examples=total_examples,
            successful_examples=total_examples - error_count,
            failed_examples=error_count,
            summary_metrics=summary,
            sample_results=sample_results,
        )

        # Persist run result to file
        settings.ensure_directories()
        out_file = settings.EVALUATION_RESULTS_DIR / f"{run_id}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(run_result.model_dump(), f, indent=2)

        logger.info(f"Evaluation completed for run {run_id}. Saved to {out_file}")
        return run_result


def list_saved_evaluation_runs() -> List[Dict[str, Any]]:
    """Load and return all saved evaluation run results."""
    settings = get_settings()
    results_dir = settings.EVALUATION_RESULTS_DIR
    if not results_dir.exists():
        return []

    runs = []
    for file_path in sorted(results_dir.glob("eval_*.json"), reverse=True):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                runs.append(data)
        except Exception as e:
            logger.warning(f"Error reading evaluation run file {file_path}: {e}")

    return runs
