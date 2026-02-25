"""
api/v1/routes/voice.py — Voice Cloning API Endpoints
=====================================================
Handles all voice-related HTTP requests:
  POST /voice/clone    — Submit a voice cloning synthesis job
  POST /voice/analyze  — Detect the accent of an uploaded audio clip
  POST /voice/blend    — Submit a blended accent synthesis job

All synthesis endpoints are async:
  1. Request arrives → validate → save audio to MinIO → create DB job → dispatch Celery task
  2. Return {job_id} immediately (HTTP 202 Accepted)
  3. Client polls GET /jobs/{job_id} or streams WebSocket /jobs/{job_id}/stream

The actual synthesis work happens in app/tasks/voice_clone.py (Celery worker).

File upload handling:
  - Multipart form data with UploadFile
  - Audio bytes read into memory, validated, uploaded to MinIO
  - MinIO object key passed to Celery task (not the bytes themselves)
    Reason: Celery serializes task args as JSON. Audio bytes are too large for JSON.
"""

from __future__ import annotations

import io
import uuid
from typing import Annotated, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field, field_validator

from app.db import crud
from app.dependencies import (
    AudioValidationDep,
    DBDep,
    PipelineDep,
    RateLimitDep,
    StoreDep,
)
from app.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/voice", tags=["Voice Cloning"])

# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────────────────────────────────────

class JobSubmittedResponse(BaseModel):
    job_id: str
    status: str = "QUEUED"
    message: str = "Job submitted. Use job_id to poll status or stream progress."
    poll_url: str
    stream_url: str


class AccentAnalysisResponse(BaseModel):
    detected_accent: str
    confidence: float
    distribution: dict[str, float]
    audio_duration_s: float


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/clone",
    response_model=JobSubmittedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a voice cloning synthesis job",
    description="""
    Upload your voice audio + select a target accent + provide text to synthesize.
    Returns a job_id immediately. The actual synthesis runs asynchronously.
    
    Monitor progress via:
    - GET /api/v1/jobs/{job_id} (polling)
    - WebSocket /api/v1/jobs/{job_id}/stream (real-time)
    """,
)
async def clone_voice(
    request: Request,
    db: DBDep,
    _audio_size_ok: AudioValidationDep,
    _rate_limit_ok: RateLimitDep,
    # Multipart form fields
    voice_file: UploadFile = File(..., description="User voice audio (WAV/MP3/FLAC, 2-30s)"),
    text: str = Form(..., min_length=1, max_length=2000, description="Text to synthesize"),
    target_accent: str = Form(..., description="Target accent ID (e.g. 'hindi', 'arabic')"),
    blend_accent: Optional[str] = Form(None, description="Second accent for blending (optional)"),
    blend_ratio: float = Form(0.5, ge=0.0, le=1.0, description="Blend ratio: 0=target_accent, 1=blend_accent"),
    accent_intensity: float = Form(0.25, ge=0.0, le=1.0, description="How strongly to apply the accent. 0.0=your voice only, 0.5=clear accent+voice preserved (recommended), 1.0=maximum accent"),
    language: str = Form("en", description="Language code"),
    top_k_references: int = Form(4, ge=1, le=12, description="Number of RAG reference clips to use"),
    session_id: Optional[str] = Form(None, description="Client session ID for grouping requests"),
):
    """
    Main voice cloning endpoint. Complete flow:
    1. Validate and read uploaded audio bytes
    2. Validate audio against configured accent labels
    3. Save audio to MinIO (input bucket)
    4. Create DB job record (status=QUEUED)
    5. Dispatch Celery task
    6. Return {job_id} with 202 Accepted
    """
    from app.config import settings

    # ── 1. Validate accent ────────────────────────────────────────────────────
    if target_accent not in settings.accent_labels:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "invalid_accent",
                "message": f"Unknown accent '{target_accent}'. Available: {settings.accent_labels}",
                "available_accents": settings.accent_labels,
            },
        )

    if blend_accent and blend_accent not in settings.accent_labels:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "invalid_blend_accent",
                "message": f"Unknown blend accent '{blend_accent}'.",
                "available_accents": settings.accent_labels,
            },
        )

    # ── 2. Read and validate uploaded audio ───────────────────────────────────
    audio_bytes = await voice_file.read()
    if len(audio_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "empty_file", "message": "Uploaded audio file is empty."},
        )

    # Basic audio validation (duration, silence check)
    try:
        from app.utils.audio import load_audio, validate_audio, AudioValidationError
        audio, sr = load_audio(io.BytesIO(audio_bytes), target_sr=22050)
        validate_audio(audio, sr)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "invalid_audio",
                "message": str(exc),
            },
        )

    # ── 3. Save input audio to MinIO ─────────────────────────────────────────
    job_id = str(uuid.uuid4())
    input_key = f"inputs/{job_id}/voice.wav"

    try:
        _upload_to_minio(audio_bytes, input_key, settings.minio_bucket_input)
    except Exception as exc:
        log.error("MinIO upload failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "storage_error", "message": "Failed to store audio. Please retry."},
        )

    # ── 4. Create DB job record ────────────────────────────────────────────────
    client_ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent", "")[:500]

    job = await crud.create_job(
        db,
        job_id=job_id,
        text=text,
        target_accent=target_accent,
        input_audio_key=input_key,
        blend_accent=blend_accent,
        blend_ratio=blend_ratio,
        accent_intensity=accent_intensity,
        language=language,
        top_k_references=top_k_references,
        client_ip=client_ip,
        user_agent=user_agent,
        session_id=session_id,
    )

    # ── 5. Dispatch Celery task ────────────────────────────────────────────────
    try:
        from app.tasks.voice_clone import clone_voice_task
        clone_voice_task.apply_async(
            kwargs={
                "job_id": job_id,
                "input_audio_key": input_key,
                "text": text,
                "target_accent": target_accent,
                "blend_accent": blend_accent,
                "blend_ratio": blend_ratio,
                "accent_intensity": accent_intensity,
                "top_k_references": top_k_references,
                "language": language,
            },
            task_id=job_id,  # Use job_id as Celery task ID for easy lookup
            queue="synthesis",
        )
    except Exception as exc:
        # Celery dispatch failed — mark job as failed immediately
        await crud.fail_job(db, job_id, f"Task dispatch failed: {exc}")
        log.error("Celery dispatch failed", job_id=job_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "queue_error", "message": "Job queue unavailable. Please retry."},
        )

    log.info("Clone job submitted", job_id=job_id, accent=target_accent)

    api_prefix = settings.api_prefix
    return JobSubmittedResponse(
        job_id=job_id,
        poll_url=f"{api_prefix}/jobs/{job_id}",
        stream_url=f"{api_prefix}/jobs/{job_id}/stream",
    )


@router.post(
    "/analyze",
    response_model=AccentAnalysisResponse,
    summary="Detect accent in uploaded audio",
    description="Upload any audio clip and get a probability distribution over all accent types.",
)
async def analyze_accent(
    request: Request,
    pipeline: PipelineDep,
    _audio_size_ok: AudioValidationDep,
    voice_file: UploadFile = File(..., description="Audio clip to analyze (WAV/MP3, 2-30s)"),
):
    """
    Synchronous endpoint — runs accent analysis directly (no Celery).
    Accent analysis is fast enough (<5s) to run in-request.
    
    Flow:
      Audio → HuBERT encoder → Qdrant kNN search → aggregate accent labels → probabilities
    """
    audio_bytes = await voice_file.read()

    try:
        from app.utils.audio import load_audio, validate_audio
        audio, sr = load_audio(io.BytesIO(audio_bytes), target_sr=22050)
        validate_audio(audio, sr)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "invalid_audio", "message": str(exc)},
        )

    duration_s = len(audio) / sr

    result = pipeline.analyze_accent(audio, sr)

    return AccentAnalysisResponse(
        detected_accent=result["detected_accent"],
        confidence=result["confidence"],
        distribution=result["distribution"],
        audio_duration_s=round(duration_s, 2),
    )


@router.post(
    "/blend",
    response_model=JobSubmittedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Synthesize with a blended accent",
    description="Blend two accent profiles at a custom ratio. E.g., 60% Hindi + 40% British.",
)
async def blend_accents(
    request: Request,
    db: DBDep,
    _audio_size_ok: AudioValidationDep,
    _rate_limit_ok: RateLimitDep,
    voice_file: UploadFile = File(...),
    text: str = Form(..., min_length=1, max_length=2000),
    accent_a: str = Form(..., description="First accent (e.g. 'hindi')"),
    accent_b: str = Form(..., description="Second accent (e.g. 'arabic')"),
    blend_ratio: float = Form(0.5, ge=0.0, le=1.0, description="0.0=pure accent_a, 1.0=pure accent_b"),
    top_k_references: int = Form(8, ge=2, le=14),
    session_id: Optional[str] = Form(None),
):
    """
    Convenience wrapper around /clone with blend parameters pre-configured.
    Delegates to the same Celery task as /clone.
    """
    from app.config import settings

    for accent in [accent_a, accent_b]:
        if accent not in settings.accent_labels:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "invalid_accent",
                    "message": f"Unknown accent '{accent}'.",
                    "available_accents": settings.accent_labels,
                },
            )

    audio_bytes = await voice_file.read()

    try:
        from app.utils.audio import load_audio, validate_audio
        audio, sr = load_audio(io.BytesIO(audio_bytes), target_sr=22050)
        validate_audio(audio, sr)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "invalid_audio", "message": str(exc)},
        )

    job_id = str(uuid.uuid4())
    input_key = f"inputs/{job_id}/voice.wav"
    _upload_to_minio(audio_bytes, input_key, settings.minio_bucket_input)

    job = await crud.create_job(
        db,
        job_id=job_id,
        text=text,
        target_accent=accent_a,
        blend_accent=accent_b,
        blend_ratio=blend_ratio,
        input_audio_key=input_key,
        top_k_references=top_k_references,
        client_ip=request.client.host if request.client else None,
        session_id=session_id,
    )

    from app.tasks.voice_clone import clone_voice_task
    clone_voice_task.apply_async(
        kwargs={
            "job_id": job_id,
            "input_audio_key": input_key,
            "text": text,
            "target_accent": accent_a,
            "blend_accent": accent_b,
            "blend_ratio": blend_ratio,
            "top_k_references": top_k_references,
        },
        task_id=job_id,
        queue="synthesis",
    )

    api_prefix = settings.api_prefix
    return JobSubmittedResponse(
        job_id=job_id,
        poll_url=f"{api_prefix}/jobs/{job_id}",
        stream_url=f"{api_prefix}/jobs/{job_id}/stream",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Private Helper
# ─────────────────────────────────────────────────────────────────────────────

def _upload_to_minio(audio_bytes: bytes, key: str, bucket: str) -> None:
    """Synchronous MinIO upload of raw audio bytes."""
    from app.config import settings
    from minio import Minio

    client = Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)

    client.put_object(
        bucket_name=bucket,
        object_name=key,
        data=io.BytesIO(audio_bytes),
        length=len(audio_bytes),
        content_type="audio/wav",
    )
