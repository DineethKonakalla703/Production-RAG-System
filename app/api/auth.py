"""Authentication dependency and raw-header verifier for protecting RAG API endpoints."""

import hmac
import logging
from typing import Mapping, Optional
from fastapi import HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer, APIKeyHeader

from app.config import get_settings

logger = logging.getLogger("rag_system.auth")

_bearer_scheme = HTTPBearer(auto_error=False)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _extract_token(
    bearer_creds: Optional[HTTPAuthorizationCredentials],
    api_key: Optional[str],
) -> Optional[str]:
    if bearer_creds is not None and bearer_creds.scheme.lower() == "bearer":
        return bearer_creds.credentials.strip()
    if api_key is not None and api_key.strip():
        return api_key.strip()
    return None


def _extract_token_from_raw_headers(headers: Mapping[str, str]) -> Optional[str]:
    """Extract Bearer token or X-API-Key directly from case-normalized HTTP headers."""
    auth_val = headers.get("authorization", "")
    if auth_val:
        parts = auth_val.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    api_key = headers.get("x-api-key", "")
    if api_key.strip():
        return api_key.strip()
    return None


def verify_raw_auth_headers(
    headers: Mapping[str, str],
    method: str = "",
    path: str = "",
) -> str:
    """Validate authentication headers without parsing request bodies (used by ASGI middleware)."""
    settings = get_settings()

    if not settings.AUTH_ENABLED:
        return "auth_disabled_dev"

    provided = _extract_token_from_raw_headers(headers)
    if not provided:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide Authorization: Bearer <token> or X-API-Key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expected = (settings.APP_ACCESS_TOKEN or "").strip()
    if not expected:
        logger.error("Protected route accessed while APP_ACCESS_TOKEN is unconfigured.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server authentication is enabled, but APP_ACCESS_TOKEN is not configured.",
        )

    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        logger.warning(f"Rejected unauthorized request to {method} {path}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return "authenticated"


def require_api_auth(
    request: Request,
    bearer_creds: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
    api_key: Optional[str] = Security(_api_key_header),
) -> str:
    """FastAPI route dependency enforcing Bearer token or X-API-Key authentication."""
    settings = get_settings()

    if not settings.AUTH_ENABLED:
        return "auth_disabled_dev"

    provided = _extract_token(bearer_creds, api_key)
    if not provided:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide Authorization: Bearer <token> or X-API-Key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expected = (settings.APP_ACCESS_TOKEN or "").strip()
    if not expected:
        logger.error("Protected route accessed while APP_ACCESS_TOKEN is unconfigured.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server authentication is enabled, but APP_ACCESS_TOKEN is not configured.",
        )

    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        logger.warning(f"Rejected unauthorized request to {request.method} {request.url.path}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return "authenticated"
