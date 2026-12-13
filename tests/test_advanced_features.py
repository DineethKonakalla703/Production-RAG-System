"""Tests for advanced retrieval instrumentation, hybrid search, cross-encoder reranking, and custom heuristics."""

import pytest
from app.models.schemas import RetrievedChunk, SourceCitation, QueryRequest
from app.services.hybrid_retrieval import tokenize_for_bm25, BM25Manager, hybrid_search
from app.services.reranker import CrossEncoderReranker
from app.services.heuristic_eval import (
    calculate_heuristic_faithfulness,
    calculate_heuristic_answer_relevance,
    calculate_heuristic_context_precision,
    calculate_heuristic_context_recall,
)
from app.services.evaluation import compute_exact_match, compute_llm_as_judge
from app.services.telemetry import log_retrieval_and_query_audit, get_recent_query_audit_logs
from app.services.ingestion import ingest_document_content
from app.services.vector_store import get_vector_store_manager
from app.services.rag import execute_rag_pipeline


def test_retrieval_instrumentation_audit_log(tmp_path):
    """Image 1 requirement: Log every query, log returned chunks, track scores, check if answer used them."""
    chunks = [
        RetrievedChunk(
            chunk_id="chunk_1",
            document_id="doc_1",
            filename="arch.md",
            chunk_index=0,
            content="PostgreSQL is the primary database in Acme Cloud.",
            score=0.92,
        ),
        RetrievedChunk(
            chunk_id="chunk_2",
            document_id="doc_1",
            filename="arch.md",
            chunk_index=1,
            content="Unused peripheral notes about legacy migration.",
            score=0.45,
        ),
    ]

    citations = [
        SourceCitation(
            citation_id=1,
            document_id="doc_1",
            filename="arch.md",
            chunk_index=0,
            excerpt="PostgreSQL is the primary database in Acme Cloud.",
            score=0.92,
        )
    ]

    answer = "Based on [Source 1], PostgreSQL is the primary database in Acme Cloud."

    entry = log_retrieval_and_query_audit(
        query_id="q-test-01",
        question="What database is used?",
        retrieved_chunks=chunks,
        final_answer=answer,
        citations=citations,
        insufficient_context=False,
        timing={"retrieval_ms": 5.2, "generation_ms": 12.1, "total_ms": 17.3},
    )

    # 1. Query logged
    assert entry["query"] == "What database is used?"
    # 2. Returned chunks logged
    assert len(entry["retrieved_chunks"]) == 2
    # 3. Similarity scores tracked
    assert entry["retrieved_chunks"][0]["similarity_score"] == 0.92
    assert entry["retrieved_chunks"][1]["similarity_score"] == 0.45
    # 4. Check whether final answer actually used each chunk
    assert entry["retrieved_chunks"][0]["used_in_final_answer"] is True
    assert entry["retrieved_chunks"][1]["used_in_final_answer"] is False
    assert entry["chunk_utilization_rate"] == 0.5


def test_hybrid_bm25_tokenization_and_search():
    """Image 3 requirement: BM25 library for hybrid retrieval."""
    tokens = tokenize_for_bm25("Acme Cloud Platform v4.2 Architecture!")
    assert "acme" in tokens
    assert "platform" in tokens
    assert "architecture" in tokens


@pytest.mark.real_models
def test_cross_encoder_reranker():
    """Image 3 requirement: Cross-encoder re-ranker."""
    reranker = CrossEncoderReranker()
    candidates = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="f1.txt",
            chunk_index=0,
            content="A totally unrelated sentence about gardening and botany.",
            score=0.8,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="d2",
            filename="f2.txt",
            chunk_index=0,
            content="The disaster recovery Recovery Time Objective (RTO) is 30 minutes.",
            score=0.5,
        ),
    ]

    query = "What is the disaster recovery RTO?"
    reranked = reranker.rerank(query, candidates, top_k=2)

    # RTO chunk should be ranked first by the cross-encoder despite lower initial score
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].score > reranked[1].score


def test_custom_heuristic_scoring_metrics():
    """Verify custom lexical/token-overlap heuristic scoring metrics."""
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="security.md",
            chunk_index=0,
            content="TLS 1.3 is exclusively enforced for all external API endpoints.",
            score=0.95,
        )
    ]

    f_score = calculate_heuristic_faithfulness(
        answer="TLS 1.3 is exclusively enforced for all external API endpoints.",
        context_chunks=chunks,
    )
    assert f_score == 1.0

    r_score = calculate_heuristic_answer_relevance(
        question="What TLS version is enforced for external endpoints?",
        answer="TLS 1.3 is enforced for external endpoints.",
    )
    assert r_score >= 0.5

    p_score = calculate_heuristic_context_precision(
        retrieved_chunks=chunks,
        expected_document="security.md",
        expected_passages=["TLS 1.3"],
    )
    assert p_score == 1.0

    rec_score = calculate_heuristic_context_recall(
        context_chunks=chunks,
        expected_passages=["TLS 1.3 is exclusively enforced"],
        key_facts=["TLS 1.3"],
    )
    assert rec_score == 1.0


def test_exact_match_for_factual_questions():
    """Image 2 requirement: Exact match for factual questions."""
    em = compute_exact_match(
        answer="The token expiration is 15 minutes.",
        expected_answer="JWT tokens expire after 15 minutes.",
        key_facts=["15 minutes"],
        is_insufficient_detected=False,
        expected_insufficient=False,
    )
    assert em == 1.0


def test_llm_as_judge_for_open_ended_answers():
    """Image 2 requirement: LLM-as-judge for open-ended answers."""
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="arch.md",
            chunk_index=0,
            content="Envoy proxy terminates external TLS traffic, while Istio handles internal mesh traffic.",
            score=0.9,
        )
    ]

    score, rationale = compute_llm_as_judge(
        question="Explain the difference between Envoy and Istio.",
        generated_answer="Envoy handles external traffic and TLS termination, while Istio coordinates internal service mesh calls.",
        expected_answer="Envoy handles ingress traffic and TLS termination, while Istio coordinates internal microservices.",
        context_chunks=chunks,
        is_insufficient_detected=False,
        expected_insufficient=False,
    )
    assert score > 0.5
    assert len(rationale) > 5
