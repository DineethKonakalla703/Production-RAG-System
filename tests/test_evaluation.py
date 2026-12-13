"""Tests for evaluation metrics and benchmark execution."""

import json
from pathlib import Path
import pytest
from app.models.schemas import RetrievedChunk, SourceCitation
from app.services.evaluation import (
    calculate_retrieval_metrics,
    calculate_groundedness,
    calculate_relevance,
    verify_citation_correctness,
    run_evaluation,
)
from app.services.ingestion import ingest_document_content
from app.services.vector_store import get_vector_store_manager


def test_retrieval_metrics_calculation():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="correct_doc.pdf",
            chunk_index=0,
            content="This contains secret alpha information.",
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="d2",
            filename="wrong_doc.pdf",
            chunk_index=0,
            content="Irrelevant text here.",
            score=0.7,
        ),
    ]

    p, r, mrr = calculate_retrieval_metrics(
        chunks,
        expected_document="correct_doc.pdf",
        expected_passages=["secret alpha"],
    )
    assert p == 0.5  # 1 out of 2 chunks relevant
    assert r == 1.0  # expected doc was retrieved
    assert mrr == 1.0  # first chunk was relevant (1/1)


def test_groundedness_calculation():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="doc.txt",
            chunk_index=0,
            content="The server runs on port 8080 using HTTPS encryption protocol.",
            score=0.9,
        )
    ]

    # Grounded answer
    grounded_answer = "Based on [Source 1], the server runs on port 8080 with HTTPS encryption."
    score = calculate_groundedness(grounded_answer, chunks, is_insufficient=False)
    assert score >= 0.5

    # Insufficient answer is considered 100% faithful to the constraint
    assert calculate_groundedness("I do not have sufficient information.", chunks, is_insufficient=True) == 1.0


def test_relevance_calculation():
    # Regular question
    score = calculate_relevance(
        answer="The JWT token expiration is 15 minutes.",
        expected_answer="JWT tokens expire after 15 minutes.",
        key_facts=["15 minutes", "JWT"],
        is_insufficient_expected=False,
        is_insufficient_detected=False,
    )
    assert score > 0.5

    # Insufficient expected and correctly detected
    score_insufficient = calculate_relevance(
        answer="I do not have sufficient information.",
        expected_answer="I do not have sufficient information.",
        key_facts=[],
        is_insufficient_expected=True,
        is_insufficient_detected=True,
    )
    assert score_insufficient == 1.0


def test_citation_correctness_verification():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="doc1.txt",
            chunk_index=0,
            content="Some text",
            score=0.9,
        )
    ]
    valid_citations = [
        SourceCitation(
            citation_id=1,
            document_id="d1",
            filename="doc1.txt",
            chunk_index=0,
            excerpt="Some text",
            score=0.9,
        )
    ]
    invalid_citations = [
        SourceCitation(
            citation_id=1,
            document_id="d99",
            filename="nonexistent.txt",
            chunk_index=0,
            excerpt="Fabricated text",
            score=0.9,
        )
    ]

    assert verify_citation_correctness(valid_citations, chunks, is_insufficient=False) is True
    assert verify_citation_correctness(invalid_citations, chunks, is_insufficient=False) is False
    assert verify_citation_correctness([], chunks, is_insufficient=True) is True


@pytest.mark.real_models
def test_full_evaluation_run(tmp_path):
    """Test full evaluation benchmark execution on a small test dataset."""
    store = get_vector_store_manager()
    doc_content = b"Quantum computing utilizes qubits for superposition and entanglement calculations."
    doc_resp = ingest_document_content(doc_content, "quantum.txt")

    test_dataset = [
        {
            "id": "t-1",
            "question": "What does quantum computing utilize for calculations?",
            "expected_document": "quantum.txt",
            "expected_passages": ["qubits for superposition"],
            "expected_answer": "It utilizes qubits for superposition.",
            "key_facts": ["qubits", "superposition"],
            "is_insufficient_context": False,
        },
        {
            "id": "t-2",
            "question": "Who won the basketball championship in 2004?",
            "expected_document": None,
            "expected_passages": [],
            "expected_answer": "I do not have sufficient information in the provided context to answer this question.",
            "key_facts": [],
            "is_insufficient_context": True,
        },
    ]

    dataset_file = tmp_path / "mini_eval.json"
    with open(dataset_file, "w", encoding="utf-8") as f:
        json.dump(test_dataset, f)

    try:
        run_result = run_evaluation(dataset_path=str(dataset_file), top_k=2)
        assert run_result.total_examples == 2
        assert run_result.successful_examples == 2
        assert run_result.failed_examples == 0
        assert run_result.summary_metrics.mrr > 0.0
        assert run_result.summary_metrics.avg_total_ms > 0.0
    finally:
        store.delete_document(doc_resp.document_id)
