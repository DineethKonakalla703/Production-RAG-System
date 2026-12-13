"""FastAPI REST routes for document ingestion, retrieval comparison, query answering, and evaluation."""

import csv
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status

from app.api.auth import require_api_auth
from app.config import get_settings
from app.models.schemas import (
    DocumentInfo,
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentDeleteResponse,
    QueryRequest,
    QueryResponse,
    RetrievalComparisonRequest,
    RetrievalComparisonResponse,
    EvaluationRunResult,
    EvaluationRunRequest,
    HealthResponse,
    LivenessResponse,
)
from app.services.ingestion import ingest_document_content, read_upload_bounded_to_temp, UploadTooLargeError
from app.services.vector_store import get_vector_store_manager, EmbeddingDimensionMismatchError
from app.services.embeddings import EmbeddingModelLoadError, EmbeddingProviderError
from app.services.reranker import RerankerModelLoadError
from app.services.retrieval import compare_retrieval_strategies
from app.services.rag import execute_rag_pipeline, LLMProviderError
from app.services.evaluation import run_evaluation, list_saved_evaluation_runs

logger = logging.getLogger("rag_system.api")

router = APIRouter()
protected_router = APIRouter(dependencies=[Depends(require_api_auth)])


@router.get(
    "/health",
    response_model=LivenessResponse,
    tags=["Diagnostics"],
    summary="Minimal Liveness Check",
    description="Unauthenticated liveness endpoint revealing no configuration, document counts, or user queries.",
)
async def health_check() -> LivenessResponse:
    settings = get_settings()
    return LivenessResponse(
        status="healthy",
        service="production-rag-system",
        auth_enabled=settings.AUTH_ENABLED,
    )


@protected_router.get(
    "/diagnostics",
    response_model=HealthResponse,
    tags=["Diagnostics"],
    summary="Authenticated Application Diagnostics",
    description="Check indexed document/chunk counts and active non-secret runtime configuration (authenticated).",
)
async def diagnostics() -> HealthResponse:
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


@protected_router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    summary="Upload and Ingest Document",
    description="Stream-validate and ingest a PDF, TXT, or Markdown document into ChromaDB and BM25.",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file to upload (PDF, TXT, Markdown)"),
    chunk_size: Optional[int] = Form(None, description="Optional custom chunk size"),
    chunk_overlap: Optional[int] = Form(None, description="Optional custom chunk overlap"),
) -> DocumentUploadResponse:
    temp_path: Optional[Path] = None
    try:
        temp_path, _, safe_name = await read_upload_bounded_to_temp(file)
        content_bytes = temp_path.read_bytes()
        return ingest_document_content(
            content_bytes=content_bytes,
            original_filename=safe_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except UploadTooLargeError as tle:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(tle),
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except EmbeddingProviderError as epe:
        logger.error(f"Embedding provider failure during upload: {epe}")
        raise HTTPException(status_code=epe.status_code, detail=str(epe))
    except (EmbeddingModelLoadError, EmbeddingDimensionMismatchError) as me:
        logger.error(f"Embedding infrastructure failure during upload: {me}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(me),
        )
    except Exception as exc:
        logger.error(f"Unexpected error during document ingestion: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing and indexing the document.",
        )
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        try:
            await file.close()
        except Exception:
            pass


@protected_router.get(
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


@protected_router.get(
    "/documents/{document_id}",
    response_model=DocumentInfo,
    tags=["Documents"],
    summary="Get Document Metadata",
    description="Retrieve metadata for a specific indexed document by ID (authenticated).",
)
async def get_document(document_id: str) -> DocumentInfo:
    store = get_vector_store_manager()
    for doc in store.list_documents():
        if doc.document_id == document_id:
            return doc
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Document with ID '{document_id}' not found.",
    )


@protected_router.delete(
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
    _, deleted_chunks = store.delete_document(document_id)

    return DocumentDeleteResponse(
        document_id=document_id,
        filename=doc_info.filename,
        deleted_chunks=deleted_chunks,
        status="deleted",
        message=f"Document '{doc_info.filename}' and its chunks have been deleted.",
    )


@protected_router.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG Query"],
    summary="Ask a Question",
    description="Query indexed documents using unified Hybrid Retrieval + Cross-Encoder Reranking and answer generation.",
)
async def query_documents(request: QueryRequest) -> QueryResponse:
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or purely whitespace.",
        )

    try:
        return execute_rag_pipeline(request)
    except LLMProviderError as lpe:
        logger.error(f"LLM provider error during query: {lpe}")
        raise HTTPException(status_code=lpe.status_code, detail=str(lpe))
    except EmbeddingProviderError as epe:
        logger.error(f"Embedding provider error during query: {epe}")
        raise HTTPException(status_code=epe.status_code, detail=str(epe))
    except (EmbeddingModelLoadError, RerankerModelLoadError, EmbeddingDimensionMismatchError) as me:
        logger.error(f"Model infrastructure error during query: {me}")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(me))
    except Exception as exc:
        logger.error(f"Error during RAG query execution: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while retrieving context or generating the answer.",
        )


@protected_router.post(
    "/retrieval/compare",
    response_model=RetrievalComparisonResponse,
    tags=["Retrieval"],
    summary="Compare Retrieval Strategies",
    description="Execute BM25, Dense MiniLM, Hybrid RRF, and Hybrid + Cross-Encoder side-by-side on the same query.",
)
async def compare_strategies(request: RetrievalComparisonRequest) -> RetrievalComparisonResponse:
    if not request.query or not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty.",
        )
    try:
        return compare_retrieval_strategies(query=request.query, top_k=request.top_k or 4)
    except EmbeddingProviderError as epe:
        raise HTTPException(status_code=epe.status_code, detail=str(epe))
    except (EmbeddingModelLoadError, RerankerModelLoadError, EmbeddingDimensionMismatchError) as me:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(me))
    except Exception as exc:
        logger.error(f"Error during retrieval comparison: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while comparing retrieval strategies.",
        )


@protected_router.post(
    "/evaluation/run",
    response_model=EvaluationRunResult,
    tags=["Evaluation"],
    summary="Execute End-to-End Evaluation Suite",
    description="Run the 60-item end-to-end QA evaluation suite over indexed sample documents.",
)
async def trigger_evaluation(
    request: Optional[EvaluationRunRequest] = None,
) -> EvaluationRunResult:
    try:
        dataset_path = request.dataset_path if request else None
        top_k = request.top_k if request else None
        return run_evaluation(dataset_path=dataset_path, top_k=top_k)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf))
    except LLMProviderError as lpe:
        raise HTTPException(status_code=lpe.status_code, detail=str(lpe))
    except Exception as exc:
        logger.error(f"Error during evaluation execution: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while executing the evaluation benchmark.",
        )


@protected_router.get(
    "/evaluation/results",
    response_model=List[Dict[str, Any]],
    tags=["Evaluation"],
    summary="Retrieve Saved End-to-End Evaluation Results",
    description="List historical end-to-end evaluation runs sorted by timestamp descending.",
)
async def get_evaluation_results() -> List[Dict[str, Any]]:
    return list_saved_evaluation_runs()


@protected_router.get(
    "/benchmarks/squad",
    response_model=Dict[str, Any],
    tags=["Evaluation"],
    summary="Load Unified SQuAD v2.0 Retrieval Benchmark Results",
    description="Return saved retrieval-only SQuAD v2.0 benchmark tables, dataset manifests, and unanswerable abstention reports.",
)
async def get_squad_benchmarks() -> Dict[str, Any]:
    base = Path("large_scale_rag_evaluation")
    payload: Dict[str, Any] = {"available": False, "benchmarks": {}}

    candidates = [
        ("small_1k", "retrieval_benchmark_results.csv", "dataset_manifest.json", "unanswerable_abstention_results.csv"),
        ("medium_5k", "retrieval_benchmark_results_5k.csv", "dataset_manifest_5k.json", "unanswerable_abstention_results_5k.csv"),
    ]
    for key, csv_name, manifest_name, abs_name in candidates:
        csv_path = base / csv_name
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        manifest = {}
        manifest_path = base / manifest_name
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
        abstention = []
        abs_path = base / abs_name
        if abs_path.exists():
            with open(abs_path, "r", encoding="utf-8") as af:
                abstention = list(csv.DictReader(af))
        payload["benchmarks"][key] = {
            "summary_rows": rows,
            "manifest": manifest,
            "abstention_rows": abstention,
        }
        payload["available"] = True

    return payload


@protected_router.get(
    "/telemetry/queries",
    response_model=List[Dict[str, Any]],
    tags=["Diagnostics"],
    summary="Query and Retrieval Audit Logs",
    description="Retrieve audit log of recent queries with returned chunks, similarity scores, and utilization status.",
)
async def get_query_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    from app.services.telemetry import get_recent_query_audit_logs
    return get_recent_query_audit_logs(limit=limit)


router.include_router(protected_router)
