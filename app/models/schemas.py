"""Pydantic schemas for request, response, and evaluation data validation."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Document Ingestion Models
# ---------------------------------------------------------------------------

class DocumentInfo(BaseModel):
    """Information about an ingested document."""
    document_id: str = Field(..., description="Unique document hash or identifier")
    filename: str = Field(..., description="Original filename")
    file_type: str = Field(..., description="File extension/type (pdf, txt, md)")
    file_size_bytes: int = Field(..., description="File size in bytes")
    total_chunks: int = Field(..., description="Number of text chunks created")
    created_at: str = Field(..., description="Ingestion ISO timestamp")


class DocumentUploadResponse(BaseModel):
    """Response returned upon document upload and indexing."""
    document_id: str
    filename: str
    file_type: str
    total_chunks: int
    status: str = Field(default="indexed", description="Status (indexed, replaced, error)")
    message: str


class DocumentListResponse(BaseModel):
    """Response returning all indexed documents."""
    documents: List[DocumentInfo]
    total_count: int


class DocumentDeleteResponse(BaseModel):
    """Response returning document deletion result."""
    document_id: str
    filename: str
    deleted_chunks: int
    status: str = "deleted"
    message: str


# ---------------------------------------------------------------------------
# Retrieval and Query Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """Incoming user question request."""
    question: str = Field(
        ...,
        min_length=2,
        max_length=2000,
        description="The natural language question to be answered",
        examples=["What are the key findings of the Q3 security report?"],
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for number of chunks to retrieve",
    )
    score_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum similarity score threshold",
    )


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with metadata and similarity score."""
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float = Field(..., description="Similarity/relevance score between 0.0 and 1.0")


class SourceCitation(BaseModel):
    """Citation referencing specific retrieved evidence."""
    citation_id: int
    document_id: str
    filename: str
    chunk_index: int
    excerpt: str
    score: float


class QueryTiming(BaseModel):
    """Execution latency profile in milliseconds."""
    retrieval_ms: float
    llm_generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    """Complete answer response from the RAG pipeline."""
    question: str
    answer: str
    insufficient_context: bool = Field(
        ...,
        description="True if context lacked sufficient evidence to answer",
    )
    citations: List[SourceCitation] = Field(
        default_factory=list,
        description="Citations directly referenced by or supporting the answer",
    )
    retrieved_chunks: List[RetrievedChunk] = Field(
        default_factory=list,
        description="All retrieved chunks that met score thresholds",
    )
    llm_provider: str = "mock"
    llm_model: str = "mock-rag-model"
    answer_status: str = Field(
        default="answered",
        description="Execution status: retrieval_abstention, llm_abstention, answered_extractive_mock, or answered_llm",
    )
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    timing: QueryTiming


# ---------------------------------------------------------------------------
# Evaluation Models
# ---------------------------------------------------------------------------

class EvaluationExample(BaseModel):
    """Single item in the evaluation ground-truth dataset."""
    id: str
    question: str
    question_type: str = Field(default="factual", description="'factual' for exact match or 'open_ended' for LLM-as-judge")
    expected_answer: str
    expected_document: Optional[str] = None
    expected_passages: List[str] = Field(default_factory=list)
    key_facts: List[str] = Field(default_factory=list)
    is_insufficient_context: bool = Field(
        default=False,
        description="True if question is an adversarial/out-of-domain test where model should decline",
    )


class EvaluationMetrics(BaseModel):
    """Aggregated evaluation metrics for a test run."""
    # Retrieval metrics
    precision_at_k: float = Field(..., description="Proportion of retrieved chunks that are relevant")
    recall_at_k: float = Field(..., description="Proportion of relevant chunks that were retrieved")
    mrr: float = Field(..., description="Mean Reciprocal Rank of first relevant chunk")
    # Dual Scoring (Exact Match for Factual, Judge for Open-Ended)
    avg_exact_match: float = Field(default=0.0, description="Exact match / factual accuracy on factual questions")
    avg_open_ended_score: float = Field(default=0.0, description="Average score on open-ended questions (LLM judge when OpenAI active, else lexical heuristic)")
    # Custom lexical/overlap heuristics (NOT external ragas library)
    heuristic_faithfulness: float = Field(default=0.0, description="Custom heuristic: ratio of answer sentences with >=50% keyword overlap in retrieved context")
    heuristic_answer_relevance: float = Field(default=0.0, description="Custom heuristic: lexical overlap between question keywords and answer")
    heuristic_context_precision: float = Field(default=0.0, description="Custom heuristic: rank-weighted document/passage hit precision")
    heuristic_context_recall: float = Field(default=0.0, description="Custom heuristic: proportion of reference facts covered in retrieved context")
    # Classical Quality checks
    groundedness_score: float = Field(..., description="Degree to which answer tokens appear in context (0-1)")
    relevance_score: float = Field(..., description="Degree to which answer covers expected key facts (0-1)")
    citation_correctness: float = Field(..., description="Proportion of citations pointing to valid retrieved sources")
    insufficient_context_accuracy: float = Field(..., description="Accuracy on out-of-domain questions")
    # Latency and reliability
    avg_retrieval_ms: float
    avg_generation_ms: float
    avg_total_ms: float
    error_rate: float


class EvaluationSampleResult(BaseModel):
    """Result for an individual evaluation sample."""
    example_id: str
    question: str
    question_type: str = "factual"
    expected_answer: str
    generated_answer: str
    retrieved_sources: List[str]
    expected_sources: List[str]
    retrieval_precision: float
    retrieval_recall: float
    reciprocal_rank: float
    exact_match_score: Optional[float] = None
    open_ended_score: Optional[float] = None
    judge_rationale: Optional[str] = None
    heuristic_faithfulness: Optional[float] = None
    heuristic_answer_relevance: Optional[float] = None
    heuristic_context_precision: Optional[float] = None
    heuristic_context_recall: Optional[float] = None
    groundedness: float
    relevance: float
    citation_correct: bool
    insufficient_context_detected: bool
    expected_insufficient: bool
    timing_ms: float
    status: str
    error: Optional[str] = None


class EvaluationRunResult(BaseModel):
    """Full persisted evaluation run result."""
    run_id: str
    timestamp: str
    llm_provider: str = "mock"
    llm_model: str = "mock-rag-model"
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    evaluation_mode: str = "custom_heuristics_offline"
    total_examples: int
    successful_examples: int
    failed_examples: int
    summary_metrics: EvaluationMetrics
    sample_results: List[EvaluationSampleResult]


class EvaluationRunRequest(BaseModel):
    """Parameters to trigger an evaluation execution."""
    dataset_path: Optional[str] = None
    top_k: Optional[int] = None


# ---------------------------------------------------------------------------
# Diagnostics & Health Models
# ---------------------------------------------------------------------------

class LivenessResponse(BaseModel):
    """Minimal unauthenticated liveness check revealing no sensitive configuration or counts."""
    status: str
    service: str
    auth_enabled: bool


class HealthResponse(BaseModel):
    """Authenticated application diagnostics and status summary."""
    status: str
    app_env: str
    indexed_documents_count: int
    total_chunks_count: int
    config: Dict[str, Any]


# ---------------------------------------------------------------------------
# Advanced Platform Extension Models
# ---------------------------------------------------------------------------

class RetrievalStrategyResult(BaseModel):
    """Result from a single retrieval strategy execution."""
    strategy_name: str
    retrieval_ms: float
    total_candidates: int
    chunks: List[RetrievedChunk]


class RetrievalComparisonRequest(BaseModel):
    """Request payload for comparing 4 retrieval strategies."""
    query: str = Field(..., min_length=2, max_length=2000, description="Query to benchmark across retrieval strategies")
    top_k: Optional[int] = Field(default=4, ge=1, le=10, description="Number of top candidates to retrieve per strategy")


class RetrievalComparisonResponse(BaseModel):
    """Side-by-side results of 4 retrieval strategies on the same query."""
    query: str
    top_k: int
    strategies: Dict[str, RetrievalStrategyResult]
    summary: Dict[str, Any]


class ChunkDetail(BaseModel):
    """Detailed chunk data including boundary indices and content."""
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    total_chunks: int
    start_char: int
    end_char: int
    content: str


class DocumentChunksResponse(BaseModel):
    """Response containing all chunk boundaries and content for a document."""
    document_id: str
    filename: str
    total_chunks: int
    chunks: List[ChunkDetail]


class AnalyticsSummaryResponse(BaseModel):
    """Aggregated analytics across documents, telemetry logs, and historical benchmarks."""
    total_documents: int
    total_chunks: int
    total_queries_logged: int
    mean_latency_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    avg_chunk_utilization_rate: float
    error_rate: float
    throughput_qps: float
    historical_benchmark: Dict[str, Any]
    live_metrics: Dict[str, Any]
    ablation_configurations: List[Dict[str, Any]]
    query_volume_timeline: List[Dict[str, Any]]


class ConfigurationUpdateRequest(BaseModel):
    """Request to safely update editable runtime parameters."""
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_score_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    log_level: Optional[str] = None


class ConfigurationResponse(BaseModel):
    """Response detailing current platform configuration."""
    current_config: Dict[str, Any]
    editable_fields: List[str]
    message: Optional[str] = None


class EvaluationJobStatusResponse(BaseModel):
    """Status of an asynchronous background evaluation run."""
    job_id: str
    status: str
    progress_pct: float
    created_at: str
    completed_at: Optional[str] = None
    result: Optional[EvaluationRunResult] = None
    error: Optional[str] = None

