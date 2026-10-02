"""Tests for text cleaning and chunking service."""

from app.services.chunking import clean_text, chunk_document


def test_clean_text_normalizes_whitespace():
    raw = "Hello   world!\r\n\r\n\r\n\r\nThis is a\xa0test.\x00"
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "\xa0" not in cleaned
    assert "\r" not in cleaned
    assert "Hello world!" in cleaned
    assert "This is a test." in cleaned


def test_clean_empty_text():
    assert clean_text("") == ""
    assert clean_text("   \n\t  ") == ""


def test_chunk_document_metadata():
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "This is an enterprise retrieval test. "
        "Each chunk must contain source metadata and character boundaries."
    )
    chunks = chunk_document(
        text=text,
        filename="sample.txt",
        document_id="doc-123",
        chunk_size=50,
        chunk_overlap=10,
    )

    assert len(chunks) > 0
    for idx, c in enumerate(chunks):
        assert c.metadata["filename"] == "sample.txt"
        assert c.metadata["document_id"] == "doc-123"
        assert c.metadata["chunk_index"] == idx
        assert c.metadata["total_chunks"] == len(chunks)
        assert c.metadata["chunk_id"] == f"doc-123_chunk_{idx}"
        assert c.metadata["start_char"] >= 0
        assert c.metadata["end_char"] > c.metadata["start_char"]


def test_chunk_document_empty_returns_empty():
    chunks = chunk_document("", "empty.txt", "doc-empty")
    assert chunks == []
