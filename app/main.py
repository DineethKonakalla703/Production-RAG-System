"""FastAPI application entry point with early ASGI auth and bounded request-body enforcement."""

import json
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.api.auth import verify_raw_auth_headers
from app.config import get_settings
from app.api.routes import router
from app.services.telemetry import init_telemetry

# Configure logging
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag_system.main")

PUBLIC_GET_PATHS = {"/health", "/", "/docs", "/redoc", "/openapi.json"}
MULTIPART_FRAMING_OVERHEAD_BYTES = 256 * 1024
DEFAULT_NON_UPLOAD_BODY_LIMIT_BYTES = 2 * 1024 * 1024


class _PayloadTooLargeError(Exception):
    """Internal sentinel raised by bounded ASGI receive wrapper when streamed bytes exceed limit."""


class EarlyAuthAndBodyLimitMiddleware:
    """Pure ASGI middleware enforcing auth BEFORE multipart parsing and bounding streamed request bodies."""

    def __init__(self, app):
        self.app = app

    @staticmethod
    async def _send_json_error(
        send,
        status_code: int,
        detail: str,
        extra_headers: dict | None = None,
    ) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        for k, v in (extra_headers or {}).items():
            headers.append((k.lower().encode("latin-1"), str(v).encode("latin-1")))
        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = (scope.get("method") or "GET").upper()
        path = scope.get("path") or ""

        # Allow CORS preflight requests to reach CORSMiddleware without credentials
        if method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        raw_headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or [])
        }

        is_public = path in PUBLIC_GET_PATHS and method in {"GET", "HEAD"}
        if not is_public:
            try:
                verify_raw_auth_headers(raw_headers, method=method, path=path)
            except HTTPException as auth_exc:
                await self._send_json_error(
                    send,
                    status_code=auth_exc.status_code,
                    detail=str(auth_exc.detail),
                    extra_headers=auth_exc.headers,
                )
                return

        if method in {"POST", "PUT", "PATCH"}:
            active_settings = get_settings()
            if path == "/documents/upload":
                max_bytes = active_settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + MULTIPART_FRAMING_OVERHEAD_BYTES
            else:
                max_bytes = DEFAULT_NON_UPLOAD_BODY_LIMIT_BYTES

            content_len_raw = raw_headers.get("content-length")
            if content_len_raw is not None:
                try:
                    if int(content_len_raw) > max_bytes:
                        await self._send_json_error(
                            send,
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=f"Request body exceeds maximum allowed size ({max_bytes} bytes).",
                        )
                        return
                except ValueError:
                    await self._send_json_error(
                        send,
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Invalid Content-Length header.",
                    )
                    return

            received_bytes = 0
            exceeded_limit = False
            response_started = False

            async def bounded_receive():
                nonlocal received_bytes, exceeded_limit
                message = await receive()
                if message.get("type") == "http.request":
                    chunk = message.get("body") or b""
                    received_bytes += len(chunk)
                    if received_bytes > max_bytes:
                        exceeded_limit = True
                        raise _PayloadTooLargeError()
                return message

            async def tracked_send(message):
                nonlocal response_started
                # Suppress downstream 400 parse-error responses triggered when bounded_receive aborts stream
                if exceeded_limit:
                    return
                if message.get("type") == "http.response.start":
                    response_started = True
                await send(message)

            try:
                await self.app(scope, bounded_receive, tracked_send)
            except _PayloadTooLargeError:
                pass

            if exceeded_limit and not response_started:
                await self._send_json_error(
                    send,
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Streamed request body exceeds maximum allowed size ({max_bytes} bytes).",
                )
            return

        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle management."""
    # Startup
    logger.info("Starting Production RAG System...")
    settings.ensure_directories()
    telemetry_status = init_telemetry()
    logger.info(f"Configuration loaded: {settings.get_public_status()}")
    logger.info(f"Telemetry status: {telemetry_status}")
    yield
    # Shutdown
    logger.info("Shutting down Production RAG System.")


def create_app() -> FastAPI:
    """Create and configure a FastAPI application instance from active Settings."""
    active_settings = get_settings()
    instance = FastAPI(
        title="Production RAG System with Telemetry & Evaluation",
        description=(
            "Enterprise Retrieval-Augmented Generation (RAG) API providing verified document question-answering, "
            "evidence citations, deterministic evaluation metrics, and optional telemetry tracing."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if active_settings.APP_ENV == "production" else "/docs",
        redoc_url=None if active_settings.APP_ENV == "production" else "/redoc",
    )

    # Inner middleware runs after CORSMiddleware so CORS headers apply even to 401/413 responses
    instance.add_middleware(EarlyAuthAndBodyLimitMiddleware)

    # Outermost middleware: explicit browser CORS origins only
    instance.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.get_cors_origins(),
        allow_credentials=active_settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    # Mount REST API router
    instance.include_router(router)

    @instance.get("/", include_in_schema=False)
    async def root():
        """Redirect root path to interactive Swagger documentation in non-production."""
        if active_settings.APP_ENV == "production":
            return JSONResponse(status_code=status.HTTP_200_OK, content={"service": "production-rag-system", "status": "ok"})
        return RedirectResponse(url="/docs")

    @instance.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Secure error handler to prevent internal trace and secret leakage in production."""
        logger.error(f"Unhandled exception on {request.method} {request.url.path}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An internal server error occurred. Please contact system administrator if this persists."
            },
        )

    return instance


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.APP_ENV == "development",
    )
