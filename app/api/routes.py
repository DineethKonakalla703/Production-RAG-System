"""FastAPI REST routes for document ingestion, query answering, and evaluation."""

import logging
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status

from app.config import get_settings
from app.models.schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentDeleteResponse,
    QueryRequest,
    QueryResponse,
    EvaluationRunResult,
    EvaluationRunRequest,
    HealthResponse,
)
from app.services.ingestion import ingest_document_content
from app.services.vector_store import get_vector_store_manager
from app.services.rag import execute_rag_pipeline
from app.services.evaluation import run_evaluation, list_saved_evaluation_runs
from app.services.telemetry import trace_span

logger = logging.getLogger("rag_system.api")

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Diagnostics"],
    summary="Application Health and Status",
    description="Check server status, indexed document/chunk counts, and active runtime configuration.",
)
async def health_check() -> HealthResponse:
    settings = get_settings()
    store = get_vector_store_manager()
    docs = store.list_documents()
    chunks_count = store.count_chunks()

    return HealthResponse(
        status="healthy",
        app_env=settings.APP_ENV,
        indexed_documents_count=len(docs),
        total_chunks_count=chunks_count,
        config=settings.get_public_status(),
    )


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    summary="Upload and Ingest Document",
    description="Upload a PDF, TXT, or Markdown document to be chunked, embedded, and stored in ChromaDB.",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file to upload (PDF, TXT, Markdown)"),
    chunk_size: Optional[int] = Form(None, description="Optional custom chunk size"),
    chunk_overlap: Optional[int] = Form(None, description="Optional custom chunk overlap"),
) -> DocumentUploadResponse:
    settings = get_settings()

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    try:
        content_bytes = await file.read()
    except Exception as e:
        logger.error(f"Failed to read uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read file stream.",
        )

    # Size check before processing
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(content_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum upload size limit of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    try:
        response = ingest_document_content(
            content_bytes=content_bytes,
            original_filename=file.filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return response
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as exc:
        logger.error(f"Unexpected error during document ingestion: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing and indexing the document.",
        )


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
    summary="List Ingested Documents",
    description="Retrieve all documents currently indexed in the vector store with their metadata.",
)
async def list_documents() -> DocumentListResponse:
    store = get_vector_store_manager()
    docs = store.list_documents()
    return DocumentListResponse(documents=docs, total_count=len(docs))


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    tags=["Documents"],
    summary="Delete Document",
    description="Remove a document and delete all its associated vector embeddings from ChromaDB.",
)
async def delete_document(document_id: str) -> DocumentDeleteResponse:
    store = get_vector_store_manager()
    docs = {d.document_id: d for d in store.list_documents()}

    if document_id not in docs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found.",
        )

    doc_info = docs[document_id]
    success, deleted_chunks = store.delete_document(document_id)

    return DocumentDeleteResponse(
        document_id=document_id,
        filename=doc_info.filename,
        deleted_chunks=deleted_chunks,
        status="deleted",
        message=f"Document '{doc_info.filename}' and its chunks have been deleted.",
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG Query"],
    summary="Ask a Question",
    description="Query indexed documents using Retrieval-Augmented Generation with citations and latency metrics.",
)
async def query_documents(request: QueryRequest) -> QueryResponse:
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or purely whitespace.",
        )

    try:
        response = execute_rag_pipeline(request)
        return response
    except Exception as exc:
        logger.error(f"Error during RAG query execution: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while retrieving context or generating the answer.",
        )


@router.post(
    "/evaluation/run",
    response_model=EvaluationRunResult,
    tags=["Evaluation"],
    summary="Execute Evaluation Benchmark",
    description="Run the evaluation benchmark dataset, compute retrieval and quality metrics, and persist results.",
)
async def trigger_evaluation(
    request: Optional[EvaluationRunRequest] = None,
) -> EvaluationRunResult:
    try:
        dataset_path = request.dataset_path if request else None
        top_k = request.top_k if request else None
        results = run_evaluation(dataset_path=dataset_path, top_k=top_k)
        return results
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(fnf),
        )
    except Exception as exc:
        logger.error(f"Error during evaluation execution: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while executing the evaluation benchmark.",
        )


@router.get(
    "/evaluation/results",
    response_model=List[Dict[str, Any]],
    tags=["Evaluation"],
    summary="Retrieve Saved Evaluation Results",
    description="List all historical evaluation benchmark runs sorted by timestamp descending.",
)
async def get_evaluation_results() -> List[Dict[str, Any]]:
    return list_saved_evaluation_runs()


@router.get(
    "/telemetry/queries",
    response_model=List[Dict[str, Any]],
    tags=["Diagnostics"],
    summary="Query and Retrieval Audit Logs",
    description="Retrieve audit log of recent queries with returned chunks, similarity scores, and utilization status in the final answer.",
)
async def get_query_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    from app.services.telemetry import get_recent_query_audit_logs
    return get_recent_query_audit_logs(limit=limit)

