"""Tests for FastAPI endpoints, authentication boundary, and error handling using TestClient."""

import io
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Unauthenticated /health exposes only liveness status and auth_enabled flag (no sensitive config/counts)."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "auth_enabled" in data
    assert "config" not in data
    assert "indexed_documents_count" not in data
    assert "openai_api_key" not in str(data)


def test_diagnostics_requires_authentication(auth_headers):
    """/diagnostics reveals config/counts only when authenticated."""
    unauth = client.get("/diagnostics")
    assert unauth.status_code == 401

    authed = client.get("/diagnostics", headers=auth_headers)
    assert authed.status_code == 200
    data = authed.json()
    assert data["status"] == "healthy"
    assert "config" in data
    assert "openai_api_key" not in str(data)


@pytest.mark.real_models
def test_upload_and_query_flow(auth_headers):
    # 1. Upload valid document
    file_content = b"The enterprise server backup runs nightly at 02:00 AM UTC."
    files = {"file": ("backup_schedule.txt", io.BytesIO(file_content), "text/plain")}

    upload_resp = client.post("/documents/upload", files=files, headers=auth_headers)
    assert upload_resp.status_code == 201
    doc_data = upload_resp.json()
    doc_id = doc_data["document_id"]
    assert doc_data["filename"] == "backup_schedule.txt"
    assert doc_data["total_chunks"] > 0

    # 2. List & retrieve document metadata
    list_resp = client.get("/documents", headers=auth_headers)
    assert list_resp.status_code == 200
    docs = list_resp.json()["documents"]
    assert any(d["document_id"] == doc_id for d in docs)

    get_resp = client.get(f"/documents/{doc_id}", headers=auth_headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["document_id"] == doc_id

    # 3. Query documents
    query_resp = client.post(
        "/query",
        json={"question": "What time does the backup run?", "top_k": 2},
        headers=auth_headers,
    )
    assert query_resp.status_code == 200
    answer_data = query_resp.json()
    assert "02:00 AM" in answer_data["answer"] or "nightly" in answer_data["answer"]
    assert answer_data["insufficient_context"] is False
    assert len(answer_data["citations"]) > 0
    assert answer_data["timing"]["total_ms"] > 0

    # 4. Delete document
    del_resp = client.delete(f"/documents/{doc_id}", headers=auth_headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    # 5. Delete non-existent returns 404
    del_404 = client.delete(f"/documents/{doc_id}", headers=auth_headers)
    assert del_404.status_code == 404


def test_upload_invalid_file_type(auth_headers):
    files = {"file": ("malware.exe", io.BytesIO(b"MZ\x90\x00"), "application/octet-stream")}
    resp = client.post("/documents/upload", files=files, headers=auth_headers)
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]


def test_query_empty_question(auth_headers):
    resp = client.post("/query", json={"question": "   "}, headers=auth_headers)
    assert resp.status_code == 400
    assert "cannot be empty" in resp.json()["detail"]


def test_get_evaluation_results(auth_headers):
    resp = client.get("/evaluation/results", headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
