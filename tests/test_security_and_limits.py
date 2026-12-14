"""Regression tests for H1 (API auth & loopback defaults), L1 (explicit CORS), and L2 (bounded upload limits)."""

import io
import pytest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.config import Settings, get_settings, reset_settings
from app.main import app, create_app
from app.services.embeddings import reset_embeddings_cache
from app.services.hybrid_retrieval import reset_bm25_manager
from app.services.vector_store import get_vector_store_manager, reset_vector_store_manager


# ---------------------------------------------------------------------------
# H1: Authentication Boundary & Loopback Default
# ---------------------------------------------------------------------------


def test_default_host_is_loopback():
    s = Settings(AUTH_ENABLED=True, APP_ACCESS_TOKEN="a" * 24)
    assert s.APP_HOST == "127.0.0.1"
    assert s.AUTH_ENABLED is True


def test_production_requires_strong_access_token():
    with pytest.raises(ValueError, match="AUTH_ENABLED must be True"):
        Settings(APP_ENV="production", AUTH_ENABLED=False, APP_ACCESS_TOKEN="a" * 24)
    with pytest.raises(ValueError, match="APP_ACCESS_TOKEN"):
        Settings(APP_ENV="production", AUTH_ENABLED=True, APP_ACCESS_TOKEN="short")


@pytest.mark.parametrize(
    "method,path,kwargs",
    [
        ("GET", "/diagnostics", {}),
        ("POST", "/documents/upload", {"files": {"file": ("a.txt", io.BytesIO(b"hi"), "text/plain")}}),
        ("GET", "/documents", {}),
        ("GET", "/documents/nonexistent", {}),
        ("DELETE", "/documents/nonexistent", {}),
        ("POST", "/query", {"json": {"question": "What is this?"}}),
        ("POST", "/retrieval/compare", {"json": {"query": "test query", "top_k": 2}}),
        ("POST", "/evaluation/run", {"json": {}}),
        ("GET", "/evaluation/results", {}),
        ("GET", "/benchmarks/squad", {}),
        ("GET", "/telemetry/queries", {}),
    ],
)
def test_unauthenticated_requests_rejected_on_protected_routes(method, path, kwargs):
    """Unauthorized callers must not upload, delete, query, or inspect config/telemetry."""
    client = TestClient(app)
    resp = client.request(method, path, **kwargs)
    assert resp.status_code == 401

    bad_resp = client.request(method, path, headers={"Authorization": "Bearer wrong-token"}, **kwargs)
    assert bad_resp.status_code == 401


def test_x_api_key_authentication_and_missing_server_token_fails_closed(monkeypatch, auth_headers):
    """X-API-Key is accepted when matching; unset server token fails closed with 503."""
    client = TestClient(app)
    resp = client.get("/documents", headers={"X-API-Key": auth_headers["Authorization"].split(" ", 1)[1]})
    assert resp.status_code == 200

    monkeypatch.setenv("APP_ACCESS_TOKEN", "")
    reset_settings()
    try:
        fail_closed = client.get("/documents", headers={"Authorization": "Bearer anything"})
        assert fail_closed.status_code == 503
    finally:
        reset_settings()


# ---------------------------------------------------------------------------
# L1: Explicit CORS Configuration Validation & Enforcement
# ---------------------------------------------------------------------------


def test_cors_rejects_wildcard_and_credential_mismatch():
    with pytest.raises(ValueError, match="Wildcard"):
        Settings(CORS_ALLOWED_ORIGINS="*", CORS_ALLOW_CREDENTIALS=False)
    with pytest.raises(ValueError, match="Wildcard"):
        Settings(CORS_ALLOWED_ORIGINS="http://localhost:8501,*", CORS_ALLOW_CREDENTIALS=True)
    with pytest.raises(ValueError, match="Invalid CORS origin"):
        Settings(CORS_ALLOWED_ORIGINS="not-a-url")


def test_cors_permits_configured_origin_and_blocks_unauthorized(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://127.0.0.1:8501,http://localhost:8501")
    monkeypatch.setenv("CORS_ALLOW_CREDENTIALS", "false")
    reset_settings()
    try:
        cors_app = create_app()
        cors_client = TestClient(cors_app)

        ok = cors_client.options(
            "/documents",
            headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"},
        )
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
        assert ok.headers.get("access-control-allow-credentials") != "true"

        blocked = cors_client.options(
            "/documents",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
        )
        assert "access-control-allow-origin" not in blocked.headers
    finally:
        reset_settings()


# ---------------------------------------------------------------------------
# L2: Bounded Upload Memory, Streaming Size Check, PDF Limits & Cleanup
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_upload_api(tmp_path, monkeypatch, auth_headers):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "test_limits")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    monkeypatch.setenv("MAX_PDF_PAGES", "5")
    reset_settings()
    reset_embeddings_cache()
    reset_vector_store_manager()
    reset_bm25_manager()
    yield tmp_path, auth_headers
    reset_settings()
    reset_embeddings_cache()
    reset_vector_store_manager()
    reset_bm25_manager()


@pytest.mark.mocked_provider
def test_upload_valid_small_and_at_limit(isolated_upload_api):
    tmp_path, auth_headers = isolated_upload_api
    client = TestClient(app)

    # 1. Valid small upload
    r1 = client.post(
        "/documents/upload",
        files={"file": ("small.txt", io.BytesIO(b"Valid small corporate backup note."), "text/plain")},
        headers=auth_headers,
    )
    assert r1.status_code == 201
    assert list((tmp_path / "uploads").glob(".staging_*")) == []

    # 2. Exactly at configured 1 MiB limit passes size validation
    exact_limit_bytes = b"A " * (512 * 1024)  # 1,048,576 bytes == 1 MiB
    r2 = client.post(
        "/documents/upload",
        files={"file": ("exact_1mb.txt", io.BytesIO(exact_limit_bytes), "text/plain")},
        headers=auth_headers,
    )
    assert r2.status_code == 201
    assert list((tmp_path / "uploads").glob(".staging_*")) == []


@pytest.mark.mocked_provider
def test_upload_oversized_aborts_before_full_read_and_cleans_temp(isolated_upload_api):
    tmp_path, auth_headers = isolated_upload_api
    client = TestClient(app)

    oversized = b"X" * (1024 * 1024 + 100_000)  # > 1 MiB
    r = client.post(
        "/documents/upload",
        files={"file": ("huge.txt", io.BytesIO(oversized), "text/plain")},
        headers=auth_headers,
    )
    assert r.status_code == 413
    assert "exceeds maximum upload size" in r.json()["detail"]
    assert list((tmp_path / "uploads").glob(".staging_*")) == []
    assert get_vector_store_manager().count_chunks() == 0


def test_upload_invalid_type_and_malformed_and_pdf_page_limit(isolated_upload_api):
    tmp_path, auth_headers = isolated_upload_api
    client = TestClient(app)

    # Invalid file type rejected before staging temp file
    bad_ext = client.post(
        "/documents/upload",
        files={"file": ("payload.zip", io.BytesIO(b"PK\x03\x04"), "application/zip")},
        headers=auth_headers,
    )
    assert bad_ext.status_code == 400
    assert list((tmp_path / "uploads").glob(".staging_*")) == []

    # Malformed PDF rejected cleanly with temp cleanup
    bad_pdf = client.post(
        "/documents/upload",
        files={"file": ("broken.pdf", io.BytesIO(b"%PDF-1.4\ncorrupted-bytes"), "application/pdf")},
        headers=auth_headers,
    )
    assert bad_pdf.status_code == 400
    assert list((tmp_path / "uploads").glob(".staging_*")) == []

    # Excessive PDF page count (> MAX_PDF_PAGES=5) rejected cleanly
    writer = PdfWriter()
    for _ in range(7):
        writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    many_pages = client.post(
        "/documents/upload",
        files={"file": ("too_many_pages.pdf", io.BytesIO(buf.getvalue()), "application/pdf")},
        headers=auth_headers,
    )
    assert many_pages.status_code == 400
    assert "PDF page count" in many_pages.json()["detail"]
    assert list((tmp_path / "uploads").glob(".staging_*")) == []


def test_upload_interrupted_stream_cleans_up_temp_file(isolated_upload_api):
    tmp_path, auth_headers = isolated_upload_api
    client = TestClient(app)

    async def broken_read(self, size=-1):
        raise ConnectionResetError("Simulated client disconnect mid-stream")

    with patch("starlette.datastructures.UploadFile.read", new=broken_read):
        r = client.post(
            "/documents/upload",
            files={"file": ("stream.txt", io.BytesIO(b"hello world"), "text/plain")},
            headers=auth_headers,
        )
    assert r.status_code == 400
    assert "Upload" in r.json()["detail"] or "Failed reading" in r.json()["detail"]
    assert list((tmp_path / "uploads").glob(".staging_*")) == []
    assert get_vector_store_manager().count_chunks() == 0


# ---------------------------------------------------------------------------
# D7: Early Auth Before Multipart Parsing & Streamed ASGI Body Limits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d7_unauthenticated_upload_rejected_before_multipart_or_body_read(isolated_upload_api):
    """Unauthenticated upload must return 401 with 0 MultiPartParser calls and 0 body reads."""
    import starlette.formparsers as fp

    tmp_path, _ = isolated_upload_api
    parse_calls = {"count": 0}
    orig_parse = fp.MultiPartParser.parse

    async def spy_parse(self, *args, **kwargs):
        parse_calls["count"] += 1
        return await orig_parse(self, *args, **kwargs)

    # 1. Via TestClient with 2 MiB body (above MAX_UPLOAD_SIZE_MB=1)
    client = TestClient(app)
    with patch.object(fp.MultiPartParser, "parse", new=spy_parse):
        r = client.post(
            "/documents/upload",
            files={"file": ("unauth.txt", io.BytesIO(b"Z" * (2 * 1024 * 1024)), "text/plain")},
        )
    assert r.status_code == 401
    assert parse_calls["count"] == 0
    assert list((tmp_path / "uploads").glob(".staging_*")) == []

    # 2. Raw ASGI invocation without Content-Length simulating 40 MB streamed chunks
    receive_calls = {"count": 0}
    sent_messages = []

    async def fake_receive():
        receive_calls["count"] += 1
        return {"type": "http.request", "body": b"A" * (1024 * 1024), "more_body": True}

    async def fake_send(msg):
        sent_messages.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/documents/upload",
        "raw_path": b"/documents/upload",
        "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=abc")],
    }
    with patch.object(fp.MultiPartParser, "parse", new=spy_parse):
        await app(scope, fake_receive, fake_send)

    assert sent_messages[0]["status"] == 401
    assert receive_calls["count"] == 0
    assert parse_calls["count"] == 0


@pytest.mark.asyncio
async def test_d7_streamed_chunked_authenticated_upload_aborts_without_content_length(isolated_upload_api):
    """Chunked/streamed body exceeding MAX_UPLOAD_SIZE_MB without Content-Length aborts cleanly at ASGI layer."""
    tmp_path, auth_headers = isolated_upload_api
    # Limit is 1 MiB + 256 KiB ASGI framing headroom = 1,310,720 bytes
    chunk_size = 512 * 1024  # 512 KiB per chunk -> 3rd chunk crosses limit!
    chunks_sent = {"count": 0}
    sent_messages = []

    async def chunked_receive():
        chunks_sent["count"] += 1
        if chunks_sent["count"] == 1:
            preamble = (
                b"--abc\r\n"
                b'Content-Disposition: form-data; name="file"; filename="stream.txt"\r\n'
                b"Content-Type: text/plain\r\n\r\n"
            )
            body = preamble + b"B" * (chunk_size - len(preamble))
        else:
            body = b"B" * chunk_size
        return {
            "type": "http.request",
            "body": body,
            "more_body": chunks_sent["count"] < 20,  # would send 10 MB total if unbounded
        }

    async def fake_send(msg):
        sent_messages.append(msg)

    token = auth_headers["Authorization"]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/documents/upload",
        "raw_path": b"/documents/upload",
        "query_string": b"",
        "headers": [
            (b"authorization", token.encode("ascii")),
            (b"transfer-encoding", b"chunked"),
            (b"content-type", b"multipart/form-data; boundary=abc"),
        ],
    }
    await app(scope, chunked_receive, fake_send)

    assert sent_messages[0]["status"] == 413
    # Aborted cleanly on the 3rd 512 KiB chunk (1.5 MiB), NEVER consuming all 20 chunks (10 MB)
    assert chunks_sent["count"] == 3
    assert list((tmp_path / "uploads").glob(".staging_*")) == []
