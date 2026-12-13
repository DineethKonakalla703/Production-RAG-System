"""Tests for file validation, extraction, path traversal defense, and ingestion."""

import io
import pytest
from pypdf import PdfWriter
from app.services.ingestion import (
    validate_file_metadata,
    sanitize_filename,
    extract_text_from_bytes,
    ingest_document_content,
)
from app.services.vector_store import get_vector_store_manager


def test_sanitize_filename_traversal():
    """Path traversal sequences must be stripped from filenames."""
    assert sanitize_filename("../../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\boot.ini") == "boot.ini"
    assert sanitize_filename("safe_document.pdf") == "safe_document.pdf"
    assert sanitize_filename("") == "uploaded_document"


def test_validate_file_metadata():
    # Valid files
    valid, err = validate_file_metadata("test.pdf", 1024)
    assert valid and err is None

    valid, err = validate_file_metadata("readme.md", 2048)
    assert valid and err is None

    valid, err = validate_file_metadata("notes.txt", 500)
    assert valid and err is None

    # Unsupported format
    valid, err = validate_file_metadata("exploit.exe", 1024)
    assert not valid
    assert "Unsupported file type" in err

    # Empty file
    valid, err = validate_file_metadata("empty.txt", 0)
    assert not valid
    assert "File is empty" in err

    # Oversized file
    valid, err = validate_file_metadata("huge.pdf", 30 * 1024 * 1024)
    assert not valid
    assert "exceeds maximum allowed limit" in err


def test_extract_text_from_txt_and_md():
    content = b"This is a test of plain text extraction."
    extracted = extract_text_from_bytes(content, "test.txt")
    assert extracted == "This is a test of plain text extraction."

    md_content = b"# Title\n\nSome **markdown** text."
    extracted_md = extract_text_from_bytes(md_content, "doc.md")
    assert "Some **markdown** text." in extracted_md


def test_extract_text_from_pdf():
    # Create a small valid PDF in memory
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    # Should not raise exception
    extracted = extract_text_from_bytes(pdf_bytes, "test.pdf")
    assert isinstance(extracted, str)


@pytest.mark.real_models
def test_ingest_and_duplicate_replacement():
    """Ingesting a document with the same name replaces existing chunks."""
    store = get_vector_store_manager()
    content_v1 = b"Version 1 of the Acme cloud security policy document."
    content_v2 = b"Version 2 of the Acme cloud security policy document with updated clauses."

    resp1 = ingest_document_content(content_v1, "security_policy.txt")
    assert resp1.filename == "security_policy.txt"
    assert resp1.total_chunks > 0

    # Ingest version 2 with same filename
    resp2 = ingest_document_content(content_v2, "security_policy.txt")
    assert resp2.filename == "security_policy.txt"

    # Only one document with this name should exist in registry
    docs = [d for d in store.list_documents() if d.filename == "security_policy.txt"]
    assert len(docs) == 1

    # Clean up
    store.delete_document(resp2.document_id)
