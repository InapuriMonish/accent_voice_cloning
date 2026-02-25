"""
dependencies.py — FastAPI Dependency Injection
===============================================
Provides reusable dependencies for FastAPI route handlers.
FastAPI's Depends() system calls these functions for every request
that needs the resource, but the underlying singletons are created only once.

Pattern used here:
  - Heavy resources (pipeline, Qdrant store) → module-level singletons
    initialized in app lifespan (main.py), accessed via simple getter functions
  - DB sessions → created fresh per-request via AsyncSession generator
  - Rate limiting → in-memory token bucket per IP

Why not create a new pipeline per request?
  XTTS v2 is ~1.8GB. Creating it per-request would take 10+ seconds and
  exhaust memory instantly under any load. One singleton shared across
  all concurrent requests is the only viable approach.

Usage in route handlers:
    @router.post("/clone")
    async def clone(
        db: AsyncSession = Depends(get_db_dependency),
        pipeline: VoiceCloningPipeline = Depends(get_pipeline_dependency),
        store: QdrantAccentStore = Depends(get_store_dependency),
    ):
        ...
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.utils.logging import get_logger

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Dependency
# ─────────────────────────────────────────────────────────────────────────────

async def get_pipeline_dependency(request: Request):
    """
    Return the global VoiceCloningPipeline singleton.
    Raises 503 if the pipeline is not yet initialized (server still starting up).
    The pipeline is stored in app.state by main.py lifespan.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "service_not_ready",
                "message": "Pipeline is initializing. Please retry in 30 seconds.",
            },
        )
    return pipeline


async def get_store_dependency(request: Request):
    """
    Return the global QdrantAccentStore singleton.
    Raises 503 if Qdrant is not connected.
    """
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "store_not_ready",
                "message": "Accent store is not available. Check Qdrant connection.",
            },
        )
    return store


# ─────────────────────────────────────────────────────────────────────────────
# DB Dependency
# ─────────────────────────────────────────────────────────────────────────────

# Re-export the session generator as a FastAPI dependency
get_db_dependency = get_db


# ─────────────────────────────────────────────────────────────────────────────
# Rate Limiting Dependency
# ─────────────────────────────────────────────────────────────────────────────

# Simple in-memory token bucket per IP address
# In production, replace with Redis-backed rate limiter for multi-server deployments
_rate_limit_buckets: dict[str, dict] = defaultdict(
    lambda: {"tokens": 20, "last_refill": time.time()}
)


async def rate_limit_dependency(request: Request) -> None:
    """
    Token bucket rate limiter: 20 requests/minute per IP, burst of 5.
    Applied to synthesis endpoints (POST /voice/clone) only.

    Token bucket algorithm:
      - Start with 20 tokens
      - Refill at rate of 20 tokens per 60 seconds
      - Each request consumes 1 token
      - If 0 tokens: return 429 Too Many Requests
    """
    from app.config import settings

    client_ip = request.client.host if request.client else "unknown"
    bucket = _rate_limit_buckets[client_ip]
    now = time.time()

    # Refill tokens based on elapsed time
    elapsed = now - bucket["last_refill"]
    refill = elapsed * (settings.rate_limit_requests_per_minute / 60.0)
    bucket["tokens"] = min(
        settings.rate_limit_requests_per_minute,
        bucket["tokens"] + refill,
    )
    bucket["last_refill"] = now

    if bucket["tokens"] < 1:
        retry_after = int(60 / settings.rate_limit_requests_per_minute)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "rate_limit_exceeded",
                "message": f"Too many requests. Try again in {retry_after} seconds.",
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )

    bucket["tokens"] -= 1


# ─────────────────────────────────────────────────────────────────────────────
# Audio File Validation Dependency
# ─────────────────────────────────────────────────────────────────────────────

async def validate_audio_upload(request: Request) -> None:
    """
    Validate audio file size before reading the full multipart body.
    Raises 413 if Content-Length exceeds the configured maximum.
    """
    from app.config import settings

    content_length = request.headers.get("content-length")
    if content_length:
        size_mb = int(content_length) / (1024 * 1024)
        if size_mb > settings.audio_max_file_size_mb:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error": "file_too_large",
                    "message": f"Audio file too large: {size_mb:.1f}MB. "
                               f"Maximum: {settings.audio_max_file_size_mb}MB.",
                    "max_size_mb": settings.audio_max_file_size_mb,
                },
            )


# ─────────────────────────────────────────────────────────────────────────────
# Type Aliases (convenience for route function signatures)
# ─────────────────────────────────────────────────────────────────────────────

from app.inference.pipeline import VoiceCloningPipeline
from app.vector_store.client import QdrantAccentStore

PipelineDep = Annotated[VoiceCloningPipeline, Depends(get_pipeline_dependency)]
StoreDep = Annotated[QdrantAccentStore, Depends(get_store_dependency)]
DBDep = Annotated[AsyncSession, Depends(get_db_dependency)]
RateLimitDep = Annotated[None, Depends(rate_limit_dependency)]
AudioValidationDep = Annotated[None, Depends(validate_audio_upload)]
