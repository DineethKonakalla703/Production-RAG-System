"""Telemetry and Observability Service.

Provides structured diagnostic logging and optional integration with
LangSmith and Arize Phoenix tracing without hard dependencies or key leaks.
"""

import os
import time
import logging
from contextlib import contextmanager
from typing import Dict, Any, Optional, Iterator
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
