"""
db/crud.py — Database CRUD Operations
======================================
All database read/write operations for the voice cloning system.
Every function is async, typed, and independent of HTTP layer.

Design principles:
  - No business logic here — pure data access
  - All functions accept an AsyncSession passed by the caller (never create sessions internally)
  - Return ORM objects, not dicts — callers decide serialization
  - Use .select() with explicit columns for performance (avoid SELECT *)
  - Bulk operations use executemany for efficiency

Usage:
    from app.db import crud
    async with get_db_context() as db:
        job = await crud.create_job(db, params)
        await crud.update_job_status(db, job.id, "SYNTHESIZING", progress=0.45)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Sequence

from sqlalchemy import select, update, func, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AccentCatalog, JobStatus, SynthesisJob, UsageAnalytics
from app.utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# SynthesisJob CRUD
# ─────────────────────────────────────────────────────────────────────────────

async def create_job(
    db: AsyncSession,
    *,
    job_id: str,
    text: str,
    target_accent: str,
    input_audio_key: Optional[str] = None,
    blend_accent: Optional[str] = None,
    blend_ratio: float = 0.5,
    accent_intensity: float = 1.0,
    language: str = "en",
    top_k_references: int = 6,
    client_ip: Optional[str] = None,
    user_agent: Optional[str] = None,
    session_id: Optional[str] = None,
) -> SynthesisJob:
    """
    Create a new synthesis job record in QUEUED state.
    Called immediately when the POST /voice/clone request is received,
    before the Celery task is dispatched.

    Returns the created SynthesisJob ORM object.
    """
    job = SynthesisJob(
        id=job_id,
        status=JobStatus.QUEUED.value,
        progress=0.0,
        text=text,
        target_accent=target_accent,
        blend_accent=blend_accent,
        blend_ratio=blend_ratio,
        accent_intensity=accent_intensity,
        language=language,
        top_k_references=top_k_references,
        input_audio_key=input_audio_key,
        client_ip=client_ip,
        user_agent=user_agent,
        session_id=session_id,
    )
    db.add(job)
    await db.flush()  # Write to DB within transaction (not committed yet)
    log.info("Job created", job_id=job_id, accent=target_accent)
    return job


async def get_job(db: AsyncSession, job_id: str) -> Optional[SynthesisJob]:
    """
    Fetch a single synthesis job by ID.
    Returns None if not found (caller should return 404).
    """
    result = await db.execute(select(SynthesisJob).where(SynthesisJob.id == job_id))
    return result.scalar_one_or_none()


async def update_job_status(
    db: AsyncSession,
    job_id: str,
    status: str,
    progress: float = 0.0,
    current_step: Optional[str] = None,
    celery_task_id: Optional[str] = None,
) -> None:
    """
    Update job status and progress. Called by Celery worker at each pipeline stage.
    Uses UPDATE statement (not ORM load) for efficiency — avoids a SELECT + UPDATE round trip.
    """
    values: dict = {"status": status, "progress": progress}

    if current_step is not None:
        values["current_step"] = current_step

    if celery_task_id is not None:
        values["celery_task_id"] = celery_task_id

    # Set started_at when job transitions from QUEUED to first active state
    if status == JobStatus.PREPROCESSING.value:
        values["started_at"] = datetime.now(timezone.utc)

    await db.execute(
        update(SynthesisJob).where(SynthesisJob.id == job_id).values(**values)
    )
    log.debug("Job status updated", job_id=job_id, status=status, progress=progress)


async def complete_job(
    db: AsyncSession,
    job_id: str,
    *,
    output_audio_key: str,
    output_audio_url: str,
    speaker_similarity: Optional[float],
    output_duration_s: Optional[float],
    num_references_used: Optional[int],
    timings: Optional[dict],
) -> None:
    """
    Mark job as SUCCESS and store all output metrics.
    Called by Celery worker when pipeline.clone() succeeds.
    """
    await db.execute(
        update(SynthesisJob)
        .where(SynthesisJob.id == job_id)
        .values(
            status=JobStatus.SUCCESS.value,
            progress=1.0,
            current_step="Complete",
            output_audio_key=output_audio_key,
            output_audio_url=output_audio_url,
            speaker_similarity=speaker_similarity,
            output_duration_s=output_duration_s,
            num_references_used=num_references_used,
            timings=timings,
            completed_at=datetime.now(timezone.utc),
        )
    )
    log.info("Job completed successfully", job_id=job_id, duration_s=output_duration_s)


async def fail_job(
    db: AsyncSession,
    job_id: str,
    error_message: str,
    increment_retry: bool = True,
) -> None:
    """
    Mark job as FAILED and record the error message.
    Called by Celery worker when pipeline.clone() raises or returns an error.
    """
    values: dict = {
        "status": JobStatus.FAILED.value,
        "error_message": error_message,
        "completed_at": datetime.now(timezone.utc),
    }
    if increment_retry:
        # Use SQL expression to atomically increment retry_count
        values["retry_count"] = SynthesisJob.retry_count + 1

    await db.execute(
        update(SynthesisJob).where(SynthesisJob.id == job_id).values(**values)
    )
    log.error("Job failed", job_id=job_id, error=error_message[:200])


async def cancel_job(db: AsyncSession, job_id: str) -> bool:
    """
    Cancel a QUEUED or in-progress job.
    Returns True if cancelled, False if job was already terminal.
    """
    result = await db.execute(
        update(SynthesisJob)
        .where(
            SynthesisJob.id == job_id,
            SynthesisJob.status.in_([JobStatus.QUEUED.value, JobStatus.PREPROCESSING.value]),
        )
        .values(
            status=JobStatus.CANCELLED.value,
            completed_at=datetime.now(timezone.utc),
        )
    )
    cancelled = result.rowcount > 0
    if cancelled:
        log.info("Job cancelled", job_id=job_id)
    return cancelled


async def list_recent_jobs(
    db: AsyncSession,
    limit: int = 50,
    offset: int = 0,
    accent_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
) -> Sequence[SynthesisJob]:
    """
    List recent jobs, newest first. Supports accent and status filtering.
    Used by the history page in the frontend.
    """
    query = select(SynthesisJob).order_by(desc(SynthesisJob.created_at))

    if accent_filter:
        query = query.where(SynthesisJob.target_accent == accent_filter)
    if status_filter:
        query = query.where(SynthesisJob.status == status_filter)

    query = query.limit(limit).offset(offset)
    result = await db.execute(query)
    return result.scalars().all()


async def get_job_stats(db: AsyncSession) -> dict:
    """
    Return aggregate statistics across all jobs.
    Used by the health endpoint and analytics dashboard.
    """
    result = await db.execute(
        select(
            func.count(SynthesisJob.id).label("total"),
            func.count(SynthesisJob.id).filter(
                SynthesisJob.status == JobStatus.SUCCESS.value
            ).label("successful"),
            func.count(SynthesisJob.id).filter(
                SynthesisJob.status == JobStatus.FAILED.value
            ).label("failed"),
            func.count(SynthesisJob.id).filter(
                SynthesisJob.status == JobStatus.QUEUED.value
            ).label("queued"),
            func.avg(SynthesisJob.speaker_similarity).label("avg_similarity"),
            func.avg(SynthesisJob.output_duration_s).label("avg_duration"),
        )
    )
    row = result.one()
    return {
        "total_jobs": row.total or 0,
        "successful_jobs": row.successful or 0,
        "failed_jobs": row.failed or 0,
        "queued_jobs": row.queued or 0,
        "success_rate": round((row.successful or 0) / max(row.total or 1, 1), 3),
        "avg_speaker_similarity": round(row.avg_similarity or 0, 3),
        "avg_output_duration_s": round(row.avg_duration or 0, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# AccentCatalog CRUD
# ─────────────────────────────────────────────────────────────────────────────

# Accent display metadata: maps internal ID to human-readable info
ACCENT_DISPLAY_INFO: dict[str, dict] = {
    "arabic":     {"display_name": "Arabic English", "region": "Middle East",   "l1_language": "Arabic",     "flag_emoji": "🇸🇦", "map_lat": 23.8, "map_lng": 45.0},
    "hindi":      {"display_name": "Hindi English",  "region": "South Asia",    "l1_language": "Hindi",      "flag_emoji": "🇮🇳", "map_lat": 20.6, "map_lng": 78.9},
    "korean":     {"display_name": "Korean English", "region": "East Asia",     "l1_language": "Korean",     "flag_emoji": "🇰🇷", "map_lat": 35.9, "map_lng": 127.7},
    "mandarin":   {"display_name": "Mandarin English","region": "East Asia",    "l1_language": "Mandarin",   "flag_emoji": "🇨🇳", "map_lat": 35.8, "map_lng": 104.2},
    "spanish":    {"display_name": "Spanish English", "region": "Latin America","l1_language": "Spanish",    "flag_emoji": "🇪🇸", "map_lat": 40.5, "map_lng": -3.7},
    "vietnamese": {"display_name": "Vietnamese English","region": "Southeast Asia","l1_language": "Vietnamese","flag_emoji": "🇻🇳", "map_lat": 14.1, "map_lng": 108.3},
    "american":   {"display_name": "American English","region": "North America", "l1_language": "English",   "flag_emoji": "🇺🇸", "map_lat": 37.1, "map_lng": -95.7},
}


async def upsert_accent_catalog(
    db: AsyncSession,
    accent_id: str,
    clip_count: int,
    speaker_ids: list[str],
    sample_audio_urls: Optional[list[str]] = None,
) -> AccentCatalog:
    """
    Insert or update an accent in the catalog.
    Called at startup to sync Qdrant distribution with the DB.
    """
    info = ACCENT_DISPLAY_INFO.get(accent_id, {
        "display_name": accent_id.title() + " English",
        "region": "Unknown",
        "l1_language": accent_id.title(),
        "flag_emoji": "🌍",
        "map_lat": None,
        "map_lng": None,
    })

    existing = await db.get(AccentCatalog, accent_id)

    if existing:
        existing.clip_count = clip_count
        existing.speaker_ids = speaker_ids
        existing.is_active = clip_count >= 5
        if sample_audio_urls:
            existing.sample_audio_urls = sample_audio_urls
        await db.flush()
        return existing

    accent = AccentCatalog(
        id=accent_id,
        clip_count=clip_count,
        speaker_ids=speaker_ids,
        sample_audio_urls=sample_audio_urls or [],
        is_active=clip_count >= 5,
        **info,
    )
    db.add(accent)
    await db.flush()
    return accent


async def list_active_accents(db: AsyncSession) -> Sequence[AccentCatalog]:
    """Return all active accents ordered by display name."""
    result = await db.execute(
        select(AccentCatalog)
        .where(AccentCatalog.is_active == True)
        .order_by(AccentCatalog.display_name)
    )
    return result.scalars().all()


async def get_accent(db: AsyncSession, accent_id: str) -> Optional[AccentCatalog]:
    """Fetch a single accent by ID."""
    return await db.get(AccentCatalog, accent_id)


async def sync_accent_catalog_from_qdrant(db: AsyncSession, distribution: dict[str, int]) -> int:
    """
    Sync the accent catalog table with current Qdrant distribution.
    Called at app startup. Returns count of accents synced.
    """
    from app.config import settings

    synced = 0
    for accent_id, clip_count in distribution.items():
        speaker_ids = settings.speakers_by_accent.get(accent_id, [])
        await upsert_accent_catalog(
            db,
            accent_id=accent_id,
            clip_count=clip_count,
            speaker_ids=speaker_ids,
        )
        synced += 1

    log.info("Accent catalog synced", total_accents=synced)
    return synced
