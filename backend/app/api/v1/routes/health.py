"""
api/v1/routes/health.py — Health Check & System Status Endpoints
================================================================
Provides operational endpoints for monitoring, load balancers, and
the frontend status display.

Endpoints:
  GET /health          — Basic liveness check (fast, used by load balancers)
  GET /health/detailed — Full system component check (slower, for dashboards)
  GET /health/models   — Model loading status
  GET /metrics/jobs    — Job statistics from DB
  GET /metrics/accents — Accent usage statistics

Health check design:
  - /health returns 200 if server is alive (even if models aren't loaded yet)
  - /health/detailed checks every subsystem: Qdrant, Redis, Postgres, MinIO, Models
  - Each component check has a 5s timeout to prevent cascading slow responses
  - Status field: "healthy" | "degraded" | "unhealthy"

Load balancer configuration:
  Configure your load balancer (Nginx, AWS ALB) to probe GET /api/v1/health
  every 10 seconds. If it returns non-200, remove the instance from rotation.
"""

from __future__ import annotations

import asyncio
import time
from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.db import crud
from app.dependencies import DBDep
from app.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/health", tags=["Health"])
metrics_router = APIRouter(prefix="/metrics", tags=["Metrics"])


# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────────────────────────────────────

class ComponentStatus(BaseModel):
    status: str          # "healthy" | "degraded" | "unhealthy"
    latency_ms: Optional[float]
    details: Optional[dict]
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    uptime_s: float
    components: Optional[dict[str, ComponentStatus]] = None


# ─────────────────────────────────────────────────────────────────────────────
# Startup Time (for uptime calculation)
# ─────────────────────────────────────────────────────────────────────────────
_startup_time = time.time()


# ─────────────────────────────────────────────────────────────────────────────
# Health Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "",
    response_model=HealthResponse,
    summary="Liveness check — is the server alive?",
    description="Fast check. Returns 200 if server is running. Used by load balancers.",
)
async def health_check(request: Request):
    """
    Simple liveness endpoint. Returns immediately without checking subsystems.
    Always returns 200 as long as the server is running.
    """
    from app.config import settings
    pipeline_ready = getattr(request.app.state, "pipeline", None) is not None

    return HealthResponse(
        status="healthy" if pipeline_ready else "starting",
        version=settings.app_version,
        environment=settings.environment.value,
        uptime_s=round(time.time() - _startup_time, 1),
    )


@router.get(
    "/detailed",
    response_model=HealthResponse,
    summary="Detailed component health check",
    description="Checks all system components: Qdrant, Redis, Postgres, MinIO, Models. May take 2-5s.",
)
async def detailed_health_check(request: Request, db: DBDep):
    """
    Full system health check. Runs all component checks concurrently
    with individual 5-second timeouts.
    """
    from app.config import settings

    # Run all component checks concurrently
    results = await asyncio.gather(
        _check_qdrant(request),
        _check_redis(),
        _check_database(db),
        _check_minio(),
        _check_models(request),
        return_exceptions=True,
    )

    component_names = ["qdrant", "redis", "database", "minio", "models"]
    components = {}
    overall_statuses = []

    for name, result in zip(component_names, results):
        if isinstance(result, Exception):
            components[name] = ComponentStatus(
                status="unhealthy",
                latency_ms=None,
                details=None,
                error=str(result),
            )
            overall_statuses.append("unhealthy")
        else:
            components[name] = result
            overall_statuses.append(result.status)

    # Determine overall status
    if "unhealthy" in overall_statuses:
        overall = "unhealthy"
    elif "degraded" in overall_statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return HealthResponse(
        status=overall,
        version=settings.app_version,
        environment=settings.environment.value,
        uptime_s=round(time.time() - _startup_time, 1),
        components=components,
    )


@router.get("/models", summary="Model loading status")
async def model_status(request: Request):
    """Returns which ML models are currently loaded in memory."""
    pipeline = getattr(request.app.state, "pipeline", None)

    if pipeline is None:
        return {"pipeline_ready": False, "models": {}}

    return {
        "pipeline_ready": True,
        "models": {
            "tts": {
                "loaded": pipeline._tts is not None,
                "name": pipeline._tts_model_name,
            },
            "speaker_encoder": {
                "loaded": pipeline._speaker_encoder is not None,
                "type": "ECAPA-TDNN",
            },
            "accent_retriever": {
                "loaded": pipeline._retriever is not None,
                "type": "Qdrant kNN",
            },
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@metrics_router.get("/jobs", summary="Synthesis job statistics")
async def job_metrics(db: DBDep):
    """Returns aggregate job statistics from the database."""
    stats = await crud.get_job_stats(db)
    return {
        "job_statistics": stats,
        "timestamp": time.time(),
    }


@metrics_router.get("/accents", summary="Accent usage statistics")
async def accent_metrics(db: DBDep, request: Request):
    """Returns per-accent job counts and quality metrics."""
    store = getattr(request.app.state, "store", None)
    distribution = store.get_accent_distribution() if store else {}
    accents = await crud.list_active_accents(db)

    return {
        "accents": [
            {
                **a.to_dict(),
                "indexed_clips": distribution.get(a.id, 0),
            }
            for a in accents
        ],
        "total_indexed_embeddings": sum(distribution.values()),
        "timestamp": time.time(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Private Component Checkers
# ─────────────────────────────────────────────────────────────────────────────

async def _check_qdrant(request: Request) -> ComponentStatus:
    t = time.time()
    try:
        store = getattr(request.app.state, "store", None)
        if store is None:
            return ComponentStatus(status="unhealthy", latency_ms=None, details=None, error="Store not initialized")

        health = await asyncio.wait_for(
            asyncio.to_thread(store.health_check),
            timeout=5.0,
        )
        latency_ms = round((time.time() - t) * 1000, 1)
        return ComponentStatus(
            status="healthy" if health["status"] == "healthy" else "unhealthy",
            latency_ms=latency_ms,
            details={
                "collection_exists": health.get("accent_collection", {}).get("status") != "error",
                "point_count": health.get("accent_collection", {}).get("points_count", 0),
            },
        )
    except Exception as exc:
        return ComponentStatus(status="unhealthy", latency_ms=None, details=None, error=str(exc))


async def _check_redis() -> ComponentStatus:
    t = time.time()
    try:
        from app.config import settings
        import redis.asyncio as aioredis

        r = aioredis.from_url(settings.redis_url)
        await asyncio.wait_for(r.ping(), timeout=5.0)
        await r.aclose()
        latency_ms = round((time.time() - t) * 1000, 1)
        return ComponentStatus(status="healthy", latency_ms=latency_ms, details={"ping": "PONG"})
    except Exception as exc:
        return ComponentStatus(status="unhealthy", latency_ms=None, details=None, error=str(exc))


async def _check_database(db) -> ComponentStatus:
    t = time.time()
    try:
        from sqlalchemy import text
        await asyncio.wait_for(db.execute(text("SELECT 1")), timeout=5.0)
        latency_ms = round((time.time() - t) * 1000, 1)
        return ComponentStatus(status="healthy", latency_ms=latency_ms, details={"connection": "ok"})
    except Exception as exc:
        return ComponentStatus(status="unhealthy", latency_ms=None, details=None, error=str(exc))


async def _check_minio() -> ComponentStatus:
    t = time.time()
    try:
        from app.config import settings
        from minio import Minio

        client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        buckets = await asyncio.to_thread(client.list_buckets)
        latency_ms = round((time.time() - t) * 1000, 1)
        return ComponentStatus(
            status="healthy",
            latency_ms=latency_ms,
            details={"buckets": [b.name for b in buckets]},
        )
    except Exception as exc:
        return ComponentStatus(status="degraded", latency_ms=None, details=None, error=str(exc))


async def _check_models(request: Request) -> ComponentStatus:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return ComponentStatus(status="degraded", latency_ms=None, details={"loaded": False}, error="Pipeline not initialized")

    loaded = {
        "tts": pipeline._tts is not None,
        "speaker_encoder": pipeline._speaker_encoder is not None,
        "retriever": pipeline._retriever is not None,
    }
    all_loaded = all(loaded.values())
    return ComponentStatus(
        status="healthy" if all_loaded else "degraded",
        latency_ms=0.0,
        details=loaded,
    )
