"""Tests for vector store retrieval and similarity search."""

import pytest
from app.services.ingestion import ingest_document_content
from app.services.retrieval import retrieve_relevant_chunks
from app.services.vector_store import get_vector_store_manager


@pytest.fixture(autouse=True)
def setup_test_documents():
    """Ingest a baseline test document before retrieval tests and clean up after."""
    store = get_vector_store_manager()
    content = (
        "The Apollo program was the third United States human spaceflight program carried out by NASA. "
        "It succeeded in landing the first humans on the Moon in 1969. "
        "Neil Armstrong and Buzz Aldrin landed the Apollo Lunar Module on July 20, 1969."
    ).encode("utf-8")

    resp = ingest_document_content(content, "apollo_history.txt")
    yield resp
    store.delete_document(resp.document_id)


@pytest.mark.real_models
def test_retrieve_relevant_chunks_success(setup_test_documents):
    chunks, latency = retrieve_relevant_chunks("Who landed on the Moon in 1969?", top_k=2)
    assert len(chunks) > 0
    assert latency >= 0.0
    first_chunk = chunks[0]
    assert first_chunk.filename == "apollo_history.txt"
    assert "Armstrong" in first_chunk.content or "Moon" in first_chunk.content
    assert 0.0 <= first_chunk.score <= 1.0


@pytest.mark.real_models
def test_retrieve_top_k_limit(setup_test_documents):
    chunks, _ = retrieve_relevant_chunks("NASA spaceflight", top_k=1)
    assert len(chunks) <= 1


@pytest.mark.real_models
def test_retrieve_irrelevant_threshold():
    """An unrelated query should return low scores or 0 chunks with high threshold."""
    chunks, _ = retrieve_relevant_chunks("quantum entanglement in superconductors", score_threshold=0.99)
    assert len(chunks) == 0
