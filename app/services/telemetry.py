"""Telemetry and Observability Service.

Provides structured diagnostic logging and optional integration with
LangSmith and Arize Phoenix tracing without hard dependencies or key leaks.
"""

import os
import re
import json
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
from typing import Dict, Any, Optional, Iterator, List
from app.config import get_settings

logger = logging.getLogger("rag_system.telemetry")

# Telemetry state
_phoenix_initialized: bool = False
_langsmith_initialized: bool = False


def sanitize_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure sensitive credentials and excessive payloads are not logged."""
    sensitive_keys = {"api_key", "token", "password", "secret", "authorization", "openai_api_key"}
    sanitized: Dict[str, Any] = {}
    for k, v in attributes.items():
        if any(secret in k.lower() for secret in sensitive_keys):
            sanitized[k] = "[REDACTED]"
        elif isinstance(v, str) and len(v) > 500:
            sanitized[k] = f"{v[:200]}... [truncated {len(v)} chars]"
        else:
            sanitized[k] = v
    return sanitized


def init_telemetry() -> Dict[str, Any]:
    """Initialize optional observability integrations if configured."""
    global _phoenix_initialized, _langsmith_initialized
    settings = get_settings()

    # 1. LangSmith Integration
    if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
        _langsmith_initialized = True
        logger.info(f"LangSmith tracing activated for project: {settings.LANGCHAIN_PROJECT}")
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        _langsmith_initialized = False

    # 2. Arize Phoenix Integration
    if settings.ENABLE_PHOENIX:
        try:
            import phoenix as px
            from openinference.instrumentation.langchain import LangChainInstrumentor

            px.launch_app()
            LangChainInstrumentor().instrument()
            _phoenix_initialized = True
            logger.info("Arize Phoenix tracing session successfully initialized.")
        except ImportError:
            logger.warning(
                "ENABLE_PHOENIX is true, but 'arize-phoenix' or 'openinference-instrumentation-langchain' "
                "is not installed. Local fallback logging will be used."
            )
            _phoenix_initialized = False
        except Exception as e:
            logger.warning(f"Failed to start Arize Phoenix session: {e}. Falling back to local logging.")
            _phoenix_initialized = False
    else:
        _phoenix_initialized = False

    return get_telemetry_status()


def get_telemetry_status() -> Dict[str, Any]:
    """Return status of telemetry systems for health diagnostics."""
    settings = get_settings()
    return {
        "langsmith": {
            "configured": bool(settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY),
            "active": _langsmith_initialized,
            "project": settings.LANGCHAIN_PROJECT if _langsmith_initialized else None,
        },
        "phoenix": {
            "configured": settings.ENABLE_PHOENIX,
            "active": _phoenix_initialized,
            "endpoint": settings.PHOENIX_COLLECTOR_ENDPOINT if _phoenix_initialized else None,
        },
        "local_logging": {
            "active": True,
            "level": settings.LOG_LEVEL,
        },
    }


@contextmanager
def trace_span(name: str, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
    """Context manager for tracing operations with timing, diagnostic logging, and error tracking."""
    attrs = sanitize_attributes(attributes or {})
    span_data: Dict[str, Any] = {
        "name": name,
        "attributes": attrs,
        "start_time": time.time(),
        "error": None,
        "duration_ms": 0.0,
    }

    t0 = time.perf_counter()
    logger.debug(f"[SPAN START] {name} | {attrs}")
    try:
        yield span_data
    except Exception as exc:
        span_data["error"] = str(exc)
        logger.error(f"[SPAN ERROR] {name} failed: {exc}", exc_info=True)
        raise
    finally:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        span_data["duration_ms"] = round(duration_ms, 2)
        status_msg = "SUCCESS" if span_data["error"] is None else "FAILED"
        logger.info(
            f"[SPAN END] {name} - {status_msg} in {span_data['duration_ms']:.2f}ms | attrs={attrs}"
        )


# ---------------------------------------------------------------------------
# Retrieval Instrumentation & Query Audit Logging
# ---------------------------------------------------------------------------

AUDIT_LOG_FILE = Path("data/telemetry/query_audit.jsonl")


def log_retrieval_and_query_audit(
    query_id: str,
    question: str,
    retrieved_chunks: List[Any],
    final_answer: str,
    citations: List[Any],
    insufficient_context: bool,
    timing: Dict[str, float],
    provider_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Instruments retrieval by logging the query, returned chunks, similarity scores,

    and checking whether the final answer actually used each chunk.
    """
    AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Check whether final answer actually used each retrieved chunk
    chunk_audit = []
    used_count = 0
    ans_lower = final_answer.lower()

    # Get set of citation chunk references
    cited_chunk_indices = {c.chunk_index for c in citations} if citations else set()
    cited_filenames = {c.filename for c in citations} if citations else set()

    for chunk in retrieved_chunks:
        # Determine if chunk was used in the final answer:
        # 1. Matches an explicit citation index + filename
        is_cited = (chunk.chunk_index in cited_chunk_indices and chunk.filename in cited_filenames)
        # 2. Or key sentences/content from the chunk appear in the answer
        has_text_overlap = False
        words = [w for w in re.findall(r"\w+", chunk.content.lower()) if len(w) > 4]
        if words and not insufficient_context:
            matching_words = sum(1 for w in words if w in ans_lower)
            has_text_overlap = (matching_words / len(words)) >= 0.25

        used_in_answer = is_cited or has_text_overlap
        if used_in_answer:
            used_count += 1

        chunk_audit.append({
            "chunk_id": getattr(chunk, "chunk_id", str(chunk)),
            "filename": getattr(chunk, "filename", "unknown"),
            "chunk_index": getattr(chunk, "chunk_index", 0),
            "similarity_score": getattr(chunk, "score", 0.0),
            "snippet": getattr(chunk, "content", "")[:150] + "...",
            "used_in_final_answer": used_in_answer,
            "was_cited": is_cited,
        })

    utilization_rate = round(used_count / len(retrieved_chunks), 4) if retrieved_chunks else 0.0

    audit_entry = {
        "query_id": query_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": question,
        "provider_info": provider_info or {},
        "retrieved_chunk_count": len(retrieved_chunks),
        "chunks_used_count": used_count,
        "chunk_utilization_rate": utilization_rate,
        "retrieved_chunks": chunk_audit,
        "insufficient_context": insufficient_context,
        "answer_snippet": final_answer[:200] + ("..." if len(final_answer) > 200 else ""),
        "timing_ms": timing,
    }

    try:
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(audit_entry) + "\n")
        max_entries = get_settings().TELEMETRY_AUDIT_MAX_ENTRIES
        with open(AUDIT_LOG_FILE, "r", encoding="utf-8") as rf:
            lines = rf.readlines()
        if len(lines) > max_entries:
            with open(AUDIT_LOG_FILE, "w", encoding="utf-8") as wf:
                wf.writelines(lines[-max_entries:])
    except Exception as e:
        logger.error(f"Failed to write query audit log: {e}")

    logger.info(
        f"[AUDIT] Query '{question[:50]}...' -> {len(retrieved_chunks)} chunks retrieved, "
        f"{used_count} used in answer (utilization: {utilization_rate:.1%})"
    )
    return audit_entry


def get_recent_query_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieve recent query audit records from disk."""
    if not AUDIT_LOG_FILE.exists():
        return []
    records = []
    try:
        with open(AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return list(reversed(records[-limit:]))
    except Exception as e:
        logger.error(f"Failed to read query audit logs: {e}")
        return []

