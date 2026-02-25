"""
main.py — FastAPI Application Entry Point
==========================================
Creates and configures the FastAPI application with:
  - Lifespan context manager (startup/shutdown hooks)
  - CORS middleware (allows frontend dev server)
  - Global exception handlers (consistent error format)
  - Request timing middleware (logs latency for every request)
  - All API routers mounted under /api/v1

Startup sequence (order matters):
  1. Initialize structured logging
  2. Connect to PostgreSQL → create tables
  3. Connect to Qdrant → verify collection exists
  4. Sync accent catalog (Qdrant → Postgres)
  5. Initialize VoiceCloningPipeline → warm up models
  6. Store all singletons in app.state for dependency injection

Shutdown sequence:
  1. Close DB connection pool
  2. No explicit model cleanup needed (GC handles it)

Run development server:
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --log-level info

Run production server:
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --log-level warning
  (workers=1 because models are loaded per-process — use Celery for parallelism)
"""

from __future__ import annotations

import time
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.utils.logging import get_logger, setup_logging

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — Startup & Shutdown
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Everything before `yield` runs at startup.
    Everything after `yield` runs at shutdown.
    """
    from app.config import settings

    # ── Startup ────────────────────────────────────────────────────────────────
    log.info(
        "Starting Accent Voice Cloning System",
        version=settings.app_version,
        environment=settings.environment.value,
        device=settings.device_mode.value,
    )

    # 1. Initialize database
    log.info("Initializing database connection...")
    from app.db.session import init_db_engine, create_all_tables
    init_db_engine(
        settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
    )
    await create_all_tables()
    log.info("Database ready")

    # 2. Connect to Qdrant vector store
    log.info("Connecting to Qdrant...")
    from app.vector_store.client import QdrantAccentStore
    try:
        store = QdrantAccentStore.connect(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
            collection_name=settings.qdrant_collection_name,
            timeout=settings.qdrant_timeout,
        )
        app.state.store = store

        # Ensure collection exists (non-destructive — skips if already exists)
        store.ensure_collection_exists(vector_dim=2048)

        collection_info = store.collection_info()
        log.info(
            "Qdrant connected",
            collection=settings.qdrant_collection_name,
            point_count=collection_info.get("points_count", 0),
        )
    except Exception as exc:
        log.error("Qdrant connection failed", error=str(exc))
        log.warning("Continuing without Qdrant — accent retrieval will fail until Qdrant is available")
        app.state.store = None

    # 3. Sync accent catalog from Qdrant to Postgres
    if app.state.store is not None:
        log.info("Syncing accent catalog...")
        try:
            from app.db.session import _session_factory
            from app.db.crud import sync_accent_catalog_from_qdrant

            distribution = store.get_accent_distribution()
            if distribution:
                async with _session_factory() as db:
                    count = await sync_accent_catalog_from_qdrant(db, distribution)
                    await db.commit()
                log.info("Accent catalog synced", accent_count=count)
            else:
                log.warning(
                    "Qdrant collection is empty. Run the indexer first:",
                    cmd="python -m app.vector_store.indexer",
                )
        except Exception as exc:
            log.warning("Accent catalog sync failed (non-fatal)", error=str(exc))

    # 4. Initialize voice cloning pipeline
    log.info("Initializing voice cloning pipeline...")
    try:
        from app.inference.pipeline import initialize_pipeline

        pipeline = initialize_pipeline(
            store=app.state.store,
            warmup=True,  # Pre-load XTTS v2 + encoders into memory
        )
        app.state.pipeline = pipeline
        log.info("Pipeline ready — all models loaded")
    except Exception as exc:
        log.error("Pipeline initialization failed", error=str(exc))
        log.warning("Serving without pipeline — synthesis requests will return 503")
        app.state.pipeline = None

    log.info("🚀 Application startup complete")

    # ── Hand control to FastAPI ────────────────────────────────────────────────
    yield

    # ── Shutdown ───────────────────────────────────────────────────────────────
    log.info("Shutting down...")

    from app.db.session import close_db_engine
    await close_db_engine()
    log.info("Database connection pool closed")

    log.info("Shutdown complete")


# ─────────────────────────────────────────────────────────────────────────────
# Application Factory
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    Called once at module import time.
    """
    from app.config import settings

    # Setup logging before anything else
    setup_logging(
        log_level=settings.log_level,
        json_logs=settings.is_production,
    )

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="""
## Accent-Aware Voice Cloning System

Upload your voice + select a target accent → synthesize your voice with that accent.

### How it works:
1. **POST /api/v1/voice/clone** — Upload voice + text + accent → get `job_id`
2. **WebSocket /api/v1/jobs/{job_id}/stream** — Stream real-time synthesis progress
3. **GET /api/v1/jobs/{job_id}** — Poll job status + get audio download URL

### Available Accents:
`GET /api/v1/accents` returns all available accent profiles.

### Accent Blending:
Mix two accents at a custom ratio with `POST /api/v1/voice/blend`.
        """,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=lifespan,
    )

    # ── CORS Middleware ────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],  # Needed for file downloads
    )

    # ── Request Timing Middleware ──────────────────────────────────────────────
    @app.middleware("http")
    async def add_request_timing(request: Request, call_next):
        """Log request latency for every HTTP request."""
        start = time.time()
        response = await call_next(request)
        duration_ms = round((time.time() - start) * 1000, 1)

        log.info(
            "HTTP request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=duration_ms,
        )

        # Add timing header for debugging
        response.headers["X-Request-Time-Ms"] = str(duration_ms)
        return response

    # ── Global Exception Handlers ──────────────────────────────────────────────

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        return JSONResponse(
            status_code=404,
            content={
                "error": "not_found",
                "message": f"Route '{request.url.path}' not found.",
                "available_docs": "/docs",
            },
        )

    @app.exception_handler(500)
    async def internal_error_handler(request: Request, exc):
        log.error(
            "Unhandled internal error",
            path=request.url.path,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected error occurred. Please retry or contact support.",
            },
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        log.error("Unhandled exception", error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "message": str(exc)},
        )

    # ── Register Routers ───────────────────────────────────────────────────────
    from app.api.v1.router import api_v1_router
    app.include_router(api_v1_router)

    # ── Root Redirect ──────────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "status": "running",
            "docs": "/docs",
            "health": "/api/v1/health",
            "accents": "/api/v1/accents",
        }

    return app


# ─────────────────────────────────────────────────────────────────────────────
# Application Instance
# ─────────────────────────────────────────────────────────────────────────────

app = create_app()
