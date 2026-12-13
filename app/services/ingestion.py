"""Document ingestion service with bounded streaming upload checks and parsing limits."""

import hashlib
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple, Optional
from fastapi import UploadFile
from pypdf import PdfReader

from app.config import get_settings
from app.models.schemas import DocumentInfo, DocumentUploadResponse
from app.services.chunking import chunk_document, clean_text
from app.services.vector_store import get_vector_store_manager
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.ingestion")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}
UPLOAD_STREAM_CHUNK_BYTES = 65_536  # 64 KiB bounded streaming chunks


class UploadTooLargeError(ValueError):
    """Raised when a streamed upload exceeds MAX_UPLOAD_SIZE_MB before buffering full file."""


def compute_sha256(content_bytes: bytes) -> str:
    """Compute deterministic SHA-256 hash for document identity."""
    return hashlib.sha256(content_bytes).hexdigest()[:16]


def sanitize_filename(filename: str) -> str:
    """Strip Windows/POSIX directory traversal sequences and unsafe characters from filenames."""
    parts = [p for p in filename.replace("\\", "/").split("/") if p]
    base_name = parts[-1] if parts else ""
    safe_name = "".join(c for c in base_name if c.isalnum() or c in "._- ")
    if not safe_name or safe_name in {".", ".."}:
        safe_name = "uploaded_document"
    return safe_name.strip()


def validate_file_extension(filename: str) -> Tuple[bool, Optional[str]]:
    """Validate file extension prior to reading stream bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return False, (
            f"Unsupported file type '{ext}'. Supported formats are: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return True, None


def validate_file_metadata(filename: str, file_size: int) -> Tuple[bool, Optional[str]]:
    """Validate file extension and file size constraints."""
    settings = get_settings()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    ext_ok, ext_err = validate_file_extension(filename)
    if not ext_ok:
        return False, ext_err

    if file_size <= 0:
        return False, "File is empty (0 bytes)."

    if file_size > max_bytes:
        return False, (
            f"File size ({file_size / (1024 * 1024):.2f} MB) exceeds maximum "
            f"allowed limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    return True, None


async def read_upload_bounded_to_temp(file: UploadFile) -> Tuple[Path, int, str]:
    """Stream UploadFile in 64 KiB chunks into a temporary file, aborting immediately if limit is exceeded.

    Returns (temp_file_path, total_bytes, sanitized_filename).
    Caller is responsible for removing temp_file_path in a finally block.
    """
    settings = get_settings()
    if not file.filename:
        raise ValueError("Uploaded file must have a valid filename.")

    safe_name = sanitize_filename(file.filename)
    ext_ok, ext_err = validate_file_extension(safe_name)
    if not ext_ok:
        raise ValueError(ext_err)

    settings.ensure_directories()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_bytes = 0
    tmp_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=settings.UPLOAD_DIR,
            prefix=".staging_",
            suffix=Path(safe_name).suffix.lower(),
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            while True:
                try:
                    chunk = await file.read(UPLOAD_STREAM_CHUNK_BYTES)
                except Exception as read_exc:
                    raise ValueError(f"Failed reading upload stream: {type(read_exc).__name__}") from read_exc
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise UploadTooLargeError(
                        f"File exceeds maximum upload size limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
                    )
                tmp_file.write(chunk)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if total_bytes <= 0:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ValueError("File is empty (0 bytes).")

    return tmp_path, total_bytes, safe_name


def extract_text_from_bytes(content_bytes: bytes, filename: str) -> str:
    """Extract plain text from uploaded PDF, TXT, or Markdown content with bounded parsing limits."""
    settings = get_settings()
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        import io
        stream = io.BytesIO(content_bytes)
        try:
            reader = PdfReader(stream)
            num_pages = len(reader.pages)
            if num_pages > settings.MAX_PDF_PAGES:
                raise ValueError(
                    f"PDF page count ({num_pages}) exceeds maximum allowed limit ({settings.MAX_PDF_PAGES})."
                )
            extracted_pages = []
            char_count = 0
            for page in reader.pages:
                page_text = page.extract_text() or ""
                char_count += len(page_text)
                if char_count > settings.MAX_EXTRACTED_TEXT_CHARS:
                    raise ValueError(
                        f"Extracted text length exceeds maximum allowed limit ({settings.MAX_EXTRACTED_TEXT_CHARS} chars)."
                    )
                extracted_pages.append(page_text)
            text = "\n\n".join(extracted_pages)
        except ValueError:
            raise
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
        if len(text) > settings.MAX_EXTRACTED_TEXT_CHARS:
            raise ValueError(
                f"Extracted text length ({len(text)}) exceeds maximum allowed limit ({settings.MAX_EXTRACTED_TEXT_CHARS} chars)."
            )
    else:
        raise ValueError(f"Unsupported extension '{ext}'")

    return text


def ingest_document_content(
    content_bytes: bytes,
    original_filename: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> DocumentUploadResponse:
    """Validate, parse, chunk, and index an uploaded document safely without orphan artifacts on failure."""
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
        # 2. Text extraction and cleaning BEFORE modifying persistent state
        raw_text = extract_text_from_bytes(content_bytes, safe_name)
        cleaned = clean_text(raw_text)

        if not cleaned:
            raise ValueError(f"Document '{safe_name}' does not contain extractable text.")

        # 3. Chunking BEFORE touching vector store or upload directory
        chunks = chunk_document(
            text=cleaned,
            filename=safe_name,
            document_id=doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            raise ValueError(f"No valid text chunks generated for '{safe_name}'.")

        doc_info = DocumentInfo(
            document_id=doc_id,
            filename=safe_name,
            file_type=ext,
            file_size_bytes=file_size,
            total_chunks=len(chunks),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # 4. Safe staged indexing into ChromaDB (preserves prior doc on failure)
        store = get_vector_store_manager()
        stored_chunks = store.add_chunks(chunks, doc_info)

        # 5. Persist archive copy in UPLOAD_DIR ONLY after vector indexing succeeded
        settings.ensure_directories()
        save_path = settings.UPLOAD_DIR / f"{doc_id}_{safe_name}"
        if not str(save_path.resolve()).startswith(str(settings.UPLOAD_DIR.resolve())):
            raise ValueError("Invalid target path detected.")
        with open(save_path, "wb") as f:
            f.write(content_bytes)

        return DocumentUploadResponse(
            document_id=doc_id,
            filename=safe_name,
            file_type=ext,
            total_chunks=stored_chunks,
            status="indexed",
            message=f"Successfully indexed '{safe_name}' into {stored_chunks} chunks.",
        )
