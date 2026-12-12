"""Document ingestion service with security validation and parsing."""

import os
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple, Optional
from pypdf import PdfReader

from app.config import get_settings
from app.models.schemas import DocumentInfo, DocumentUploadResponse
from app.services.chunking import chunk_document, clean_text
from app.services.vector_store import get_vector_store_manager
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.ingestion")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def compute_sha256(content_bytes: bytes) -> str:
    """Compute deterministic SHA-256 hash for document identity."""
    return hashlib.sha256(content_bytes).hexdigest()[:16]


def sanitize_filename(filename: str) -> str:
    """Strip Windows/POSIX directory traversal sequences and unsafe characters from filenames."""
    # Split on both '/' and '\' so Windows paths sanitize identically on Linux/macOS
    parts = [p for p in filename.replace("\\", "/").split("/") if p]
    base_name = parts[-1] if parts else ""
    safe_name = "".join(c for c in base_name if c.isalnum() or c in "._- ")
    if not safe_name or safe_name in {".", ".."}:
        safe_name = "uploaded_document"
    return safe_name.strip()


def validate_file_metadata(filename: str, file_size: int) -> Tuple[bool, Optional[str]]:
    """Validate file extension and file size constraints."""
    settings = get_settings()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return False, (
            f"Unsupported file type '{ext}'. Supported formats are: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if file_size <= 0:
        return False, "File is empty (0 bytes)."

    if file_size > max_bytes:
        return False, (
            f"File size ({file_size / (1024 * 1024):.2f} MB) exceeds maximum "
            f"allowed limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    return True, None


def extract_text_from_bytes(content_bytes: bytes, filename: str) -> str:
    """Extract plain text from uploaded PDF, TXT, or Markdown content."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        import io
        stream = io.BytesIO(content_bytes)
        try:
            reader = PdfReader(stream)
            extracted_pages = []
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                extracted_pages.append(page_text)
            text = "\n\n".join(extracted_pages)
        except Exception as e:
            raise ValueError(f"Failed to parse PDF document '{filename}': {str(e)}")
    elif ext in {".txt", ".md", ".markdown"}:
        try:
            text = content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = content_bytes.decode("latin-1")
            except Exception as e:
                raise ValueError(f"Failed to decode text document '{filename}': {str(e)}")
    else:
        raise ValueError(f"Unsupported extension '{ext}'")

    return text


def ingest_document_content(
    content_bytes: bytes,
    original_filename: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> DocumentUploadResponse:
    """Validate, parse, chunk, and index an uploaded document into the vector store."""
    settings = get_settings()
    safe_name = sanitize_filename(original_filename)
    file_size = len(content_bytes)

    # 1. Validation
    is_valid, error_msg = validate_file_metadata(safe_name, file_size)
    if not is_valid:
        raise ValueError(error_msg)

    doc_id = compute_sha256(content_bytes)
    ext = Path(safe_name).suffix.lower().lstrip(".")

    with trace_span(
        "ingestion.process_document",
        {"filename": safe_name, "document_id": doc_id, "size_bytes": file_size},
    ):
        # 2. Text extraction
        raw_text = extract_text_from_bytes(content_bytes, safe_name)
        cleaned = clean_text(raw_text)

        if not cleaned:
            raise ValueError(f"Document '{safe_name}' does not contain extractable text.")

        # 3. Save copy securely to upload directory
        settings.ensure_directories()
        save_path = settings.UPLOAD_DIR / f"{doc_id}_{safe_name}"
        # Ensure path stays inside upload directory
        if not str(save_path.resolve()).startswith(str(settings.UPLOAD_DIR.resolve())):
            raise ValueError("Invalid target path detected.")

        with open(save_path, "wb") as f:
            f.write(content_bytes)

        # 4. Chunking
        chunks = chunk_document(
            text=cleaned,
            filename=safe_name,
            document_id=doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            raise ValueError(f"No valid text chunks generated for '{safe_name}'.")

        # 5. Document metadata model
        doc_info = DocumentInfo(
            document_id=doc_id,
            filename=safe_name,
            file_type=ext,
            file_size_bytes=file_size,
            total_chunks=len(chunks),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # 6. Index into ChromaDB
        store = get_vector_store_manager()
        stored_chunks = store.add_chunks(chunks, doc_info)

        return DocumentUploadResponse(
            document_id=doc_id,
            filename=safe_name,
            file_type=ext,
            total_chunks=stored_chunks,
            status="indexed",
            message=f"Successfully indexed '{safe_name}' into {stored_chunks} chunks.",
        )
