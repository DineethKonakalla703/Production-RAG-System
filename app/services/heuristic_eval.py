"""Custom lexical and token-overlap answer/context evaluation heuristics.

NOTE: These metrics are deterministic lexical heuristics inspired by standard RAG
evaluation concepts (faithfulness, answer relevance, context precision, context recall).
They do NOT invoke the external `ragas` library or an LLM judge.
"""

import re
import logging
from typing import List, Dict, Optional
from app.models.schemas import RetrievedChunk

logger = logging.getLogger("rag_system.heuristic_eval")


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation."""
    return re.sub(r"[^\w\s]", " ", text.lower()).strip()


def calculate_heuristic_faithfulness(
    answer: str,
    context_chunks: List[RetrievedChunk],
    is_insufficient: bool = False,
) -> float:
    """Custom Heuristic Faithfulness: Token-overlap ratio of answer sentences present in context."""
    if is_insufficient:
        return 1.0

    if not context_chunks or not answer.strip():
        return 0.0

    context_text = " ".join(c.content.lower() for c in context_chunks)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 10]

    if not sentences:
        return 1.0

    grounded_sentences = 0
    for s in sentences:
        tokens = [t for t in normalize_text(s).split() if len(t) > 3]
        if not tokens:
            grounded_sentences += 1
            continue
        matches = sum(1 for t in tokens if t in context_text)
        if (matches / len(tokens)) >= 0.5:
            grounded_sentences += 1

    return round(grounded_sentences / len(sentences), 4)


def calculate_heuristic_answer_relevance(
    question: str,
    answer: str,
    is_insufficient: bool = False,
) -> float:
    """Custom Heuristic Answer Relevance: Token overlap between question keywords and answer."""
    if is_insufficient:
        return 1.0

    q_tokens = set(t for t in normalize_text(question).split() if len(t) > 3)
    a_tokens = set(t for t in normalize_text(answer).split() if len(t) > 3)

    if not q_tokens or not a_tokens:
        return 0.5

    intersection = q_tokens.intersection(a_tokens)
    overlap = len(intersection) / len(q_tokens)
    return round(min(1.0, max(0.2, overlap * 1.5)), 4)


def calculate_heuristic_context_precision(
    retrieved_chunks: List[RetrievedChunk],
    expected_document: Optional[str],
    expected_passages: List[str],
) -> float:
    """Custom Heuristic Context Precision: Average precision weighted by rank in retrieved chunks."""
    if not expected_document:
        return 1.0 if not retrieved_chunks else 0.0

    if not retrieved_chunks:
        return 0.0

    precision_at_k_sum = 0.0
    relevant_count = 0

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        is_relevant = (chunk.filename == expected_document) or any(
            p.lower() in chunk.content.lower() for p in expected_passages
        )
        if is_relevant:
            relevant_count += 1
            precision_at_k_sum += relevant_count / rank

    if relevant_count == 0:
        return 0.0

    return round(precision_at_k_sum / len(retrieved_chunks), 4)


def calculate_heuristic_context_recall(
    context_chunks: List[RetrievedChunk],
    expected_passages: List[str],
    key_facts: List[str],
    is_insufficient: bool = False,
) -> float:
    """Custom Heuristic Context Recall: Proportion of reference key facts covered in context."""
    if is_insufficient:
        return 1.0

    if not context_chunks:
        return 0.0

    combined_context = " ".join(c.content.lower() for c in context_chunks)
    targets = expected_passages if expected_passages else key_facts
    if not targets:
        return 1.0

    recalled = 0
    for target in targets:
        t_clean = normalize_text(target)
        target_words = [w for w in t_clean.split() if len(w) > 3]
        if not target_words:
            recalled += 1
            continue
        matches = sum(1 for w in target_words if w in combined_context)
        if (matches / len(target_words)) >= 0.5:
            recalled += 1

    return round(recalled / len(targets), 4)


def evaluate_heuristic_metrics(
    question: str,
    answer: str,
    context_chunks: List[RetrievedChunk],
    expected_document: Optional[str],
    expected_passages: List[str],
    key_facts: List[str],
    is_insufficient: bool,
) -> Dict[str, float]:
    """Compute complete custom heuristic evaluation scorecard for a single sample."""
    return {
        "heuristic_faithfulness": calculate_heuristic_faithfulness(answer, context_chunks, is_insufficient),
        "heuristic_answer_relevance": calculate_heuristic_answer_relevance(question, answer, is_insufficient),
        "heuristic_context_precision": calculate_heuristic_context_precision(
            context_chunks, expected_document, expected_passages
        ),
        "heuristic_context_recall": calculate_heuristic_context_recall(
            context_chunks, expected_passages, key_facts, is_insufficient
        ),
    }
