"""
api/v1/routes/accents.py — Accent Catalog API Endpoints
========================================================
Provides the frontend with all information it needs to populate the accent
selector, world map, and preview players.

Endpoints:
  GET /accents               — List all available accents with metadata
  GET /accents/{id}          — Get a single accent with full details
  GET /accents/{id}/samples  — Get pre-signed audio sample URLs for preview
  GET /audio/{file_id}       — Stream/download a synthesized output audio file

Data flow:
  AccentCatalog table (Postgres) → fast accent listing (no Qdrant query needed)
  Qdrant → retriever.list_available_accents() → used only for real-time counts
  MinIO → pre-signed URLs for audio sample playback in browser
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.db import crud
from app.dependencies import DBDep, StoreDep
from app.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/accents", tags=["Accents"])


# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────────────────────────────────────

class AccentSummary(BaseModel):
    id: str
    display_name: str
    region: Optional[str]
    l1_language: Optional[str]
    flag_emoji: Optional[str]
    clip_count: int
    is_active: bool
    coordinates: Optional[dict]  # {lat, lng} for world map


class AccentDetail(AccentSummary):
    speaker_ids: list[str]
    sample_audio_urls: list[str]


class AccentListResponse(BaseModel):
    accents: list[AccentSummary]
    total: int


class SamplesResponse(BaseModel):
    accent_id: str
    display_name: str
    samples: list[str]  # Pre-signed MinIO URLs


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "",
    response_model=AccentListResponse,
    summary="List all available accent profiles",
    description="Returns all active accents with metadata for the UI accent selector and world map.",
)
async def list_accents(
    db: DBDep,
    active_only: bool = Query(True, description="If True, only return accents with sufficient indexed data"),
):
    """
    Returns accent catalog from Postgres (fast — no Qdrant query).
    The catalog is synced with Qdrant distribution at app startup.
    """
    accents = await crud.list_active_accents(db) if active_only else await _list_all_accents(db)

    return AccentListResponse(
        accents=[
            AccentSummary(**a.to_dict()) for a in accents
        ],
        total=len(accents),
    )


@router.get(
    "/{accent_id}",
    response_model=AccentDetail,
    summary="Get details for a specific accent",
)
async def get_accent(
    accent_id: str,
    db: DBDep,
    store: StoreDep,
):
    """
    Returns full accent details including speaker IDs and live clip count from Qdrant.
    The live count may differ from the catalog if indexing happened after the last sync.
    """
    accent = await crud.get_accent(db, accent_id)
    if accent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "accent_not_found",
                "message": f"Accent '{accent_id}' not found. Check /accents for available accents.",
            },
        )

    # Get live clip count from Qdrant for accuracy
    distribution = store.get_accent_distribution()
    live_count = distribution.get(accent_id, accent.clip_count)

    detail = accent.to_dict()
    detail["clip_count"] = live_count  # Override with live count

    return AccentDetail(**detail)


@router.get(
    "/{accent_id}/samples",
    response_model=SamplesResponse,
    summary="Get sample audio URLs for accent preview",
    description="Returns pre-signed MinIO URLs for sample audio clips. URLs expire in 1 hour.",
)
async def get_accent_samples(
    accent_id: str,
    db: DBDep,
    store: StoreDep,
    n: int = Query(3, ge=1, le=8, description="Number of sample clips to return"),
):
    """
    Retrieves sample audio files for a given accent and returns pre-signed URLs
    that the browser can use directly for audio playback.

    Source of samples: L2 Arctic WAV files on disk (served via MinIO).
    If MinIO doesn't have them yet, retrieves directly from Qdrant metadata
    and serves the raw file paths (for local development).
    """
    accent = await crud.get_accent(db, accent_id)
    if accent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "accent_not_found", "message": f"Accent '{accent_id}' not found."},
        )

    # Try to get pre-signed URLs from stored catalog first
    if accent.sample_audio_urls:
        sample_urls = accent.sample_audio_urls[:n]
        return SamplesResponse(
            accent_id=accent_id,
            display_name=accent.display_name,
            samples=sample_urls,
        )

    # Fall back: query Qdrant for real reference clip paths
    from app.vector_store.retriever import AccentRetriever
    retriever = AccentRetriever(store, default_top_k=n, min_duration_s=3.0)

    try:
        result = retriever.retrieve_by_accent(accent_id, top_k=n, use_cache=False)
        # Return file paths for local dev (in production, these would be MinIO URLs)
        sample_paths = [ref.audio_path for ref in result.references if ref.audio_path]
        return SamplesResponse(
            accent_id=accent_id,
            display_name=accent.display_name,
            samples=sample_paths[:n],
        )
    except Exception as exc:
        log.warning("Failed to retrieve samples", accent=accent_id, error=str(exc))
        return SamplesResponse(
            accent_id=accent_id,
            display_name=accent.display_name,
            samples=[],
        )


@router.get(
    "/distribution/live",
    summary="Get live accent distribution from Qdrant",
    description="Returns current clip counts per accent directly from Qdrant. Slower than /accents.",
)
async def get_live_distribution(store: StoreDep):
    """
    Queries Qdrant directly for the current accent embedding distribution.
    Useful for debugging indexing completeness.
    """
    distribution = store.get_accent_distribution()
    total = sum(v for v in distribution.values() if v >= 0)

    return {
        "distribution": distribution,
        "total_embeddings": total,
        "accents_with_data": [a for a, c in distribution.items() if c > 0],
        "empty_accents": [a for a, c in distribution.items() if c == 0],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Audio File Download
# ─────────────────────────────────────────────────────────────────────────────

audio_router = APIRouter(prefix="/audio", tags=["Audio"])


@audio_router.get(
    "/{job_id}",
    summary="Download synthesized audio for a job",
    response_description="WAV audio file stream",
)
async def download_audio(job_id: str, db: DBDep):
    """
    Stream the synthesized audio file for a completed job.
    Regenerates the MinIO pre-signed URL if it has expired.
    Returns the audio as a streaming WAV response.
    """
    job = await crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "job_not_found", "message": f"Job '{job_id}' not found."},
        )

    if job.status != "SUCCESS":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "job_not_complete",
                "message": f"Job is {job.status}. Audio not available until job succeeds.",
                "current_status": job.status,
            },
        )

    if not job.output_audio_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "audio_not_found", "message": "Audio file not found in storage."},
        )

    # Stream audio from MinIO
    try:
        from app.config import settings
        from minio import Minio

        client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )

        response = client.get_object(settings.minio_bucket_output, job.output_audio_key)

        def audio_stream():
            try:
                for chunk in response.stream(32 * 1024):  # 32KB chunks
                    yield chunk
            finally:
                response.close()
                response.release_conn()

        filename = f"voice_clone_{job_id[:8]}_{job.target_accent}.wav"
        return StreamingResponse(
            audio_stream(),
            media_type="audio/wav",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    except Exception as exc:
        log.error("Audio download failed", job_id=job_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "storage_error", "message": "Failed to retrieve audio from storage."},
        )


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

async def _list_all_accents(db):
    """List all accents including inactive ones."""
    from sqlalchemy import select
    from app.db.models import AccentCatalog
    result = await db.execute(select(AccentCatalog).order_by(AccentCatalog.display_name))
    return result.scalars().all()
