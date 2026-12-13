"""FastAPI application entry point for the Production RAG System."""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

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

    # Cross-Origin Resource Sharing (CORS) - explicit origins only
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
