"""
api/v1/routes/jobs.py — Job Status & WebSocket Streaming
=========================================================
Provides two ways for clients to track synthesis job progress:

1. GET /jobs/{job_id}        — HTTP polling (simple, works everywhere)
2. WS  /jobs/{job_id}/stream — WebSocket streaming (real-time, preferred)

WebSocket Protocol:
  Client connects → server sends last known state (if any) → server listens to
  Redis pub/sub channel "job_progress:{job_id}" → forwards each message to client
  → connection closes when job reaches terminal state (SUCCESS/FAILED/CANCELLED)

Message format (JSON):
  {
    "job_id": "abc-123",
    "status": "SYNTHESIZING",
    "progress": 0.45,
    "message": "Running XTTS v2 synthesis...",
    "timestamp": "2026-02-24T10:30:00Z"
  }

Final SUCCESS message also includes:
  {
    "status": "SUCCESS",
    "output_audio_url": "https://...",
    "metrics": { "speaker_similarity": 0.87, ... }
  }

Why Redis pub/sub?
  The FastAPI server and Celery worker are separate processes (different memory).
  The worker publishes progress events to Redis. The API server subscribes and
  forwards to the connected WebSocket client. This decouples the worker from
  the WebSocket connection — the worker doesn't need to know about HTTP at all.
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel

from app.db import crud
from app.dependencies import DBDep
from app.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/jobs", tags=["Jobs"])

TERMINAL_STATUSES = {"SUCCESS", "FAILED", "CANCELLED"}


# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────────────────────────────────────

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    current_step: Optional[str]
    target_accent: str
    blend_accent: Optional[str]
    text: str
    output_audio_url: Optional[str]
    metrics: Optional[dict]
    error: Optional[str]
    created_at: Optional[str]
    completed_at: Optional[str]
    duration_s: Optional[float]


class JobListResponse(BaseModel):
    jobs: list[JobStatusResponse]
    total: int
    limit: int
    offset: int


# ─────────────────────────────────────────────────────────────────────────────
# HTTP Polling Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{job_id}",
    response_model=JobStatusResponse,
    summary="Get synthesis job status",
    description="Poll this endpoint to check job progress. For real-time updates, use the WebSocket endpoint.",
)
async def get_job_status(job_id: str, db: DBDep):
    """
    Returns current job status from the database.
    If job is SUCCESS and the output URL has expired, regenerates it.
    """
    job = await crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "job_not_found", "message": f"Job '{job_id}' not found."},
        )

    job_dict = job.to_dict()

    # Regenerate pre-signed URL if job is complete (URLs expire after 1 hour)
    if job.status == "SUCCESS" and job.output_audio_key:
        try:
            fresh_url = _regenerate_presigned_url(job.output_audio_key)
            job_dict["output_audio_url"] = fresh_url
        except Exception as exc:
            log.warning("Failed to regenerate URL", job_id=job_id, error=str(exc))

    return JobStatusResponse(**job_dict)


@router.get(
    "",
    response_model=JobListResponse,
    summary="List recent synthesis jobs",
)
async def list_jobs(
    db: DBDep,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    accent: Optional[str] = Query(None, description="Filter by target accent"),
    status_filter: Optional[str] = Query(None, alias="status", description="Filter by status"),
):
    """Return paginated list of recent synthesis jobs, newest first."""
    jobs = await crud.list_recent_jobs(
        db,
        limit=limit,
        offset=offset,
        accent_filter=accent,
        status_filter=status_filter,
    )
    return JobListResponse(
        jobs=[JobStatusResponse(**j.to_dict()) for j in jobs],
        total=len(jobs),
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/{job_id}",
    summary="Cancel a queued or in-progress job",
    status_code=status.HTTP_200_OK,
)
async def cancel_job(job_id: str, db: DBDep):
    """
    Cancel a QUEUED or PREPROCESSING job.
    Cannot cancel jobs that are already SYNTHESIZING (XTTS v2 does not support mid-synthesis cancellation).
    """
    job = await crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "job_not_found"},
        )

    if job.status in TERMINAL_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "already_terminal",
                "message": f"Job is already in terminal state: {job.status}. Cannot cancel.",
            },
        )

    cancelled = await crud.cancel_job(db, job_id)
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "cannot_cancel",
                "message": "Job cannot be cancelled in its current state (likely already running).",
            },
        )

    # Also revoke the Celery task
    try:
        from app.tasks.workers import celery_app
        celery_app.control.revoke(job_id, terminate=False)
    except Exception as exc:
        log.warning("Celery revoke failed (non-fatal)", job_id=job_id, error=str(exc))

    return {"job_id": job_id, "status": "CANCELLED", "message": "Job cancelled."}


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket Streaming Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.websocket("/{job_id}/stream")
async def stream_job_progress(
    websocket: WebSocket,
    job_id: str,
):
    """
    WebSocket endpoint for real-time job progress streaming.

    Protocol:
    1. Client connects
    2. Server sends the last known job state (if any — for clients connecting late)
    3. Server subscribes to Redis pub/sub channel "job_progress:{job_id}"
    4. Each Redis message is forwarded to the WebSocket client as JSON
    5. Connection closes when job reaches SUCCESS, FAILED, or CANCELLED

    The client should:
    - Connect after submitting a job
    - Parse each JSON message
    - Show progress bar based on "progress" field
    - On status=SUCCESS, display audio player with output_audio_url
    - On status=FAILED, display error message
    - Handle disconnection and reconnect if needed
    """
    await websocket.accept()
    log.info("WebSocket connected", job_id=job_id, client=str(websocket.client))

    try:
        from app.config import settings
        import redis.asyncio as aioredis

        # ── Step 1: Send last known state immediately ──────────────────────────
        # This handles clients connecting after the job has already progressed.
        r = aioredis.from_url(settings.redis_url, decode_responses=True)
        last_state = await r.get(f"job_last_state:{job_id}")
        if last_state:
            await websocket.send_text(last_state)
            # If already terminal, close immediately
            state_data = json.loads(last_state)
            if state_data.get("status") in TERMINAL_STATUSES:
                await websocket.close(code=1000, reason="Job already complete")
                return

        # ── Step 2: Subscribe to Redis pub/sub ─────────────────────────────────
        pubsub = r.pubsub()
        await pubsub.subscribe(f"job_progress:{job_id}")

        # ── Step 3: Forward messages until terminal state ──────────────────────
        try:
            async for message in _redis_message_stream(pubsub, timeout_seconds=300):
                if message is None:
                    # Ping to keep connection alive
                    await websocket.send_json({"type": "ping"})
                    continue

                # Forward the raw JSON message to the WebSocket client
                await websocket.send_text(message)

                # Check if job has reached a terminal state
                try:
                    data = json.loads(message)
                    if data.get("status") in TERMINAL_STATUSES:
                        log.info("Job reached terminal state", job_id=job_id, status=data["status"])
                        break
                except json.JSONDecodeError:
                    pass

        finally:
            await pubsub.unsubscribe(f"job_progress:{job_id}")
            await pubsub.close()
            await r.aclose()

    except WebSocketDisconnect:
        log.info("WebSocket disconnected by client", job_id=job_id)
    except Exception as exc:
        log.error("WebSocket error", job_id=job_id, error=str(exc))
        try:
            await websocket.send_json({
                "type": "error",
                "message": "Server error in progress stream. Please poll /jobs/{job_id} instead.",
            })
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
        log.info("WebSocket closed", job_id=job_id)


async def _redis_message_stream(pubsub, timeout_seconds: int = 300):
    """
    Async generator that yields messages from Redis pub/sub.
    Yields None every 15 seconds (heartbeat) if no message arrives.
    Raises StopAsyncIteration if timeout_seconds elapsed with no terminal event.
    """
    heartbeat_interval = 15   # Send ping every 15s to keep WebSocket alive
    max_iterations = timeout_seconds // heartbeat_interval

    for _ in range(max_iterations):
        try:
            # Wait up to heartbeat_interval seconds for a message
            message = await asyncio.wait_for(
                pubsub.get_message(ignore_subscribe_messages=True),
                timeout=heartbeat_interval,
            )
        except asyncio.TimeoutError:
            message = None

        if message and message["type"] == "message":
            yield message["data"]
        else:
            yield None  # Heartbeat ping


# ─────────────────────────────────────────────────────────────────────────────
# Private Helper
# ─────────────────────────────────────────────────────────────────────────────

def _regenerate_presigned_url(output_key: str) -> str:
    """Regenerate an expired MinIO pre-signed URL."""
    from app.config import settings
    from minio import Minio
    from datetime import timedelta

    client = Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )
    return client.presigned_get_object(
        bucket_name=settings.minio_bucket_output,
        object_name=output_key,
        expires=timedelta(hours=1),
    )
