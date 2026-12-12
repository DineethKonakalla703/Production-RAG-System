"""Evaluation framework with Exact Match for factual questions, OpenAI/heuristic judge, and custom lexical heuristics."""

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
from app.services.rag import execute_rag_pipeline, get_llm_model, LLMProviderError
from app.services.heuristic_eval import evaluate_heuristic_metrics
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.evaluation")


def normalize_text_for_match(text: str) -> str:
    """Normalize text by lowercasing, removing punctuation, and collapsing whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def calculate_retrieval_metrics(
    retrieved_chunks: List[RetrievedChunk],
    expected_document: Optional[str],
    expected_passages: List[str],
) -> Tuple[float, float, float]:
    """Calculate Precision@k, document/passage hit recall, and Reciprocal Rank for a single query."""
    if not expected_document:
        if not retrieved_chunks:
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0

    if not retrieved_chunks:
        return 0.0, 0.0, 0.0

    k = len(retrieved_chunks)
    relevant_hits = 0
    reciprocal_rank = 0.0

    for rank, chunk in enumerate(retrieved_chunks, start=1):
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


def compute_exact_match(
    answer: str,
    expected_answer: str,
    key_facts: List[str],
    is_insufficient_detected: bool,
    expected_insufficient: bool,
) -> float:
    """Compute Normalized Exact Match (EM) and key fact coverage for factual questions."""
    if expected_insufficient:
        return 1.0 if is_insufficient_detected else 0.0

    if is_insufficient_detected and not expected_insufficient:
        return 0.0

    norm_ans = normalize_text_for_match(answer)
    norm_exp = normalize_text_for_match(expected_answer)

    if norm_exp in norm_ans or norm_ans in norm_exp:
        return 1.0

    if key_facts:
        found = sum(1 for fact in key_facts if normalize_text_for_match(fact) in norm_ans)
        fact_ratio = found / len(key_facts)
        if fact_ratio == 1.0:
            return 1.0
        return round(fact_ratio, 4)

    return 0.0


def evaluate_open_ended_answer(
    question: str,
    generated_answer: str,
    expected_answer: str,
    context_chunks: List[RetrievedChunk],
    is_insufficient_detected: bool,
    expected_insufficient: bool,
) -> Tuple[float, str]:
    """Score open-ended answers using OpenAI LLM-as-Judge (when openai active) or explicit lexical heuristic (mock mode).

    Never silently falls back to the heuristic if LLM_PROVIDER='openai' fails.
    """
    if expected_insufficient:
        if is_insufficient_detected:
            return 1.0, "Correctly declined unanswerable/out-of-domain question."
        return 0.0, "Failed to decline unanswerable question; output speculative answer."

    if is_insufficient_detected and not expected_insufficient:
        return 0.0, "Incorrectly reported insufficient context when answer existed."

    settings = get_settings()
    context_text = " ".join(c.content for c in context_chunks)[:2000]

    if settings.LLM_PROVIDER == "openai":
        judge_prompt = f"""You are an impartial expert evaluator judging a RAG system's response.
[Question]: {question}
[Retrieved Context]: {context_text}
[Reference Gold Standard Answer]: {expected_answer}
[Candidate Generated Answer]: {generated_answer}

Grade the candidate answer from 0.0 (completely inaccurate/unfaithful) to 1.0 (perfect, grounded, complete).
Format your response exactly as:
SCORE: <float between 0.0 and 1.0>
RATIONALE: <brief explanation>
"""
        llm = get_llm_model()
        from langchain_core.messages import HumanMessage

        try:
            resp = llm.invoke([HumanMessage(content=judge_prompt)])
            text = resp.content if hasattr(resp, "content") else str(resp)
            match = re.search(r"SCORE:\s*([\d\.]+)", text)
            score = float(match.group(1)) if match else 0.0
            return round(min(1.0, max(0.0, score)), 4), f"OpenAI Judge ({settings.LLM_MODEL}): {text.strip()}"
        except Exception as exc:
            raise LLMProviderError(f"OpenAI LLM judge call failed ({type(exc).__name__}): {exc}", status_code=502) from exc

    # Explicit offline token-overlap heuristic (mock mode)
    norm_ans = normalize_text_for_match(generated_answer)
    norm_exp = normalize_text_for_match(expected_answer)
    exp_words = set(norm_exp.split())
    ans_words = set(norm_ans.split())

    intersection = exp_words.intersection(ans_words)
    token_recall = len(intersection) / len(exp_words) if exp_words else 1.0
    norm_ctx = normalize_text_for_match(context_text)
    ctx_words = set(norm_ctx.split())
    grounded_tokens = len(ans_words.intersection(ctx_words)) / len(ans_words) if ans_words else 1.0

    score = round((token_recall * 0.6) + (grounded_tokens * 0.4), 4)
    rationale = f"Offline Lexical Heuristic (mock mode): token_recall={token_recall:.2f}, context_support={grounded_tokens:.2f}."
    return min(1.0, max(0.0, score)), rationale


# Backwards-compatible alias kept only for internal callers, using strict non-silent behavior
compute_llm_as_judge = evaluate_open_ended_answer


def calculate_groundedness(
    answer: str,
    retrieved_chunks: List[RetrievedChunk],
    is_insufficient: bool,
) -> float:
    """Measure the degree to which generated claim tokens appear in retrieved context."""
    if is_insufficient:
        return 1.0

    if not retrieved_chunks or not answer.strip():
        return 0.0

    combined_context = " ".join(c.content.lower() for c in retrieved_chunks)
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
    fact_score = 1.0
    if key_facts:
        facts_found = sum(1 for fact in key_facts if fact.lower() in answer_lower)
        fact_score = facts_found / len(key_facts)

    expected_tokens = set(re.findall(r"\w+", expected_answer.lower()))
    stopwords = {"a", "an", "the", "in", "is", "of", "and", "to", "for", "with", "on"}
    expected_content_tokens = expected_tokens - stopwords

    overlap_score = 1.0
    if expected_content_tokens:
        found_tokens = sum(1 for tok in expected_content_tokens if tok in answer_lower)
        overlap_score = found_tokens / len(expected_content_tokens)

    composite = (fact_score * 0.7) + (overlap_score * 0.3)
    return round(min(1.0, max(0.0, composite)), 4)


def verify_citation_correctness(
    citations: List[SourceCitation],
    retrieved_chunks: List[RetrievedChunk],
    is_insufficient: bool,
) -> bool:
    """Verify that every generated citation corresponds to a valid retrieved chunk."""
    if is_insufficient:
        return len(citations) == 0

    if not citations:
        return False

    valid_filenames = {c.filename for c in retrieved_chunks}
    for cit in citations:
        if cit.document_id and cit.filename not in valid_filenames:
            return False

    return True


def run_evaluation(
    dataset_path: Optional[str] = None,
    top_k: Optional[int] = None,
) -> EvaluationRunResult:
    """Execute complete end-to-end evaluation benchmark over dataset and persist results."""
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
    exact_matches = []
    open_ended_scores = []
    h_faith_list = []
    h_relevance_list = []
    h_c_prec_list = []
    h_c_rec_list = []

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
    eval_mode = "openai_live" if settings.LLM_PROVIDER == "openai" else "custom_heuristics_offline"

    with trace_span("evaluation.run", {"run_id": run_id, "total_samples": total_examples, "llm_provider": settings.LLM_PROVIDER}):
        for ex in examples:
            t0 = time.perf_counter()
            try:
                req = QueryRequest(question=ex.question, top_k=top_k)
                res = execute_rag_pipeline(req)

                retrieval_latencies.append(res.timing.retrieval_ms)
                generation_latencies.append(res.timing.llm_generation_ms)
                total_latencies.append(res.timing.total_ms)

                p_at_k, r_at_k, mrr = calculate_retrieval_metrics(
                    res.retrieved_chunks,
                    ex.expected_document,
                    ex.expected_passages,
                )
                retrieval_precisions.append(p_at_k)
                retrieval_recalls.append(r_at_k)
                reciprocal_ranks.append(mrr)

                em_score = None
                oe_score = None
                judge_rationale = None

                if ex.question_type == "factual":
                    em_score = compute_exact_match(
                        answer=res.answer,
                        expected_answer=ex.expected_answer,
                        key_facts=ex.key_facts,
                        is_insufficient_detected=res.insufficient_context,
                        expected_insufficient=ex.is_insufficient_context,
                    )
                    exact_matches.append(em_score)
                else:
                    oe_score, judge_rationale = evaluate_open_ended_answer(
                        question=ex.question,
                        generated_answer=res.answer,
                        expected_answer=ex.expected_answer,
                        context_chunks=res.retrieved_chunks,
                        is_insufficient_detected=res.insufficient_context,
                        expected_insufficient=ex.is_insufficient_context,
                    )
                    open_ended_scores.append(oe_score)

                h_card = evaluate_heuristic_metrics(
                    question=ex.question,
                    answer=res.answer,
                    context_chunks=res.retrieved_chunks,
                    expected_document=ex.expected_document,
                    expected_passages=ex.expected_passages,
                    key_facts=ex.key_facts,
                    is_insufficient=res.insufficient_context,
                )
                h_faith_list.append(h_card["heuristic_faithfulness"])
                h_relevance_list.append(h_card["heuristic_answer_relevance"])
                h_c_prec_list.append(h_card["heuristic_context_precision"])
                h_c_rec_list.append(h_card["heuristic_context_recall"])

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

                cit_correct = verify_citation_correctness(
                    res.citations,
                    res.retrieved_chunks,
                    res.insufficient_context,
                )
                if cit_correct:
                    citation_correct_count += 1

                if ex.is_insufficient_context:
                    insufficient_total += 1
                    if res.insufficient_context:
                        insufficient_correct_count += 1

                elapsed_sample_ms = (time.perf_counter() - t0) * 1000.0
                sample_results.append(
                    EvaluationSampleResult(
                        example_id=ex.id,
                        question=ex.question,
                        question_type=ex.question_type,
                        expected_answer=ex.expected_answer,
                        generated_answer=res.answer,
                        retrieved_sources=[c.filename for c in res.retrieved_chunks],
                        expected_sources=[ex.expected_document] if ex.expected_document else [],
                        retrieval_precision=p_at_k,
                        retrieval_recall=r_at_k,
                        reciprocal_rank=mrr,
                        exact_match_score=em_score,
                        open_ended_score=oe_score,
                        judge_rationale=judge_rationale,
                        heuristic_faithfulness=h_card["heuristic_faithfulness"],
                        heuristic_answer_relevance=h_card["heuristic_answer_relevance"],
                        heuristic_context_precision=h_card["heuristic_context_precision"],
                        heuristic_context_recall=h_card["heuristic_context_recall"],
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
                        question_type=ex.question_type,
                        expected_answer=ex.expected_answer,
                        generated_answer="",
                        retrieved_sources=[],
                        expected_sources=[ex.expected_document] if ex.expected_document else [],
                        retrieval_precision=0.0,
                        retrieval_recall=0.0,
                        reciprocal_rank=0.0,
                        exact_match_score=0.0,
                        open_ended_score=0.0,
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
            avg_exact_match=avg(exact_matches),
            avg_open_ended_score=avg(open_ended_scores),
            heuristic_faithfulness=avg(h_faith_list),
            heuristic_answer_relevance=avg(h_relevance_list),
            heuristic_context_precision=avg(h_c_prec_list),
            heuristic_context_recall=avg(h_c_rec_list),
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
            llm_provider=settings.LLM_PROVIDER,
            llm_model=settings.LLM_MODEL,
            embedding_provider=settings.EMBEDDING_PROVIDER,
            embedding_model=settings.EMBEDDING_MODEL,
            reranker_model=settings.RERANKER_MODEL,
            evaluation_mode=eval_mode,
            total_examples=total_examples,
            successful_examples=total_examples - error_count,
            failed_examples=error_count,
            summary_metrics=summary,
            sample_results=sample_results,
        )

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
