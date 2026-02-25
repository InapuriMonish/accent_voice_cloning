"""
tasks/voice_clone.py — Celery Voice Cloning Task
=================================================
The async Celery task that executes the full voice cloning pipeline.
This runs in a separate worker process from the FastAPI server.

Communication flow:
  1. FastAPI route creates DB job record (status=QUEUED)
  2. FastAPI route dispatches this Celery task with job_id
  3. Task runs pipeline, updating DB status at each step
  4. Task publishes progress events to Redis pub/sub channel
  5. FastAPI WebSocket endpoint subscribes to that channel
  6. WebSocket pushes progress JSON to the connected browser client

Why Redis pub/sub for progress?
  The Celery result backend stores the final result, but not intermediate progress.
  Redis pub/sub is the right tool: publish from worker, subscribe from API server.
  Channel name: f"job_progress:{job_id}"
  Message format: { "status": "SYNTHESIZING", "progress": 0.45, "message": "..." }

Audio file storage:
  Input audio uploaded by user → stored in MinIO bucket 'voice-inputs' on upload
  Output audio synthesized by worker → stored in MinIO bucket 'voice-outputs'
  Both referenced in DB by object key (not URL, since URLs expire)
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.tasks.workers import celery_app
from app.utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Progress Publisher
# ─────────────────────────────────────────────────────────────────────────────

class ProgressPublisher:
    """
    Publishes job progress events to Redis pub/sub.
    The FastAPI WebSocket handler subscribes to these events and
    forwards them to the connected browser client.
    """

    def __init__(self, job_id: str, redis_url: str):
        self._job_id = job_id
        self._redis_url = redis_url
        self._channel = f"job_progress:{job_id}"
        self._redis = None

    def _get_redis(self):
        if self._redis is None:
            import redis as redis_lib
            self._redis = redis_lib.from_url(self._redis_url, decode_responses=True)
        return self._redis

    def publish(self, status: str, progress: float, message: str) -> None:
        """
        Publish a progress event to Redis.
        Non-blocking — if Redis is down, we log and continue (don't fail the task).
        """
        payload = json.dumps({
            "job_id": self._job_id,
            "status": status,
            "progress": round(progress, 3),
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        try:
            r = self._get_redis()
            r.publish(self._channel, payload)
            # Also store last known state with expiry (for clients that connect late)
            r.setex(f"job_last_state:{self._job_id}", 3600, payload)
        except Exception as exc:
            log.warning("Progress publish failed", job_id=self._job_id, error=str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Storage Helper
# ─────────────────────────────────────────────────────────────────────────────

class AudioStorageManager:
    """Handles audio file upload/download from MinIO object storage."""

    def __init__(self, endpoint: str, access_key: str, secret_key: str, secure: bool = False):
        self._endpoint = endpoint
        self._access_key = access_key
        self._secret_key = secret_key
        self._secure = secure
        self._client = None

    def _get_client(self):
        if self._client is None:
            from minio import Minio
            self._client = Minio(
                self._endpoint,
                access_key=self._access_key,
                secret_key=self._secret_key,
                secure=self._secure,
            )
        return self._client

    def download_audio(self, bucket: str, key: str, target_sr: int = 22050):
        """Download audio from MinIO, return (numpy_array, sample_rate)."""
        client = self._get_client()
        response = client.get_object(bucket, key)
        audio_bytes = response.read()
        response.close()

        from app.utils.audio import load_audio
        audio, sr = load_audio(io.BytesIO(audio_bytes), target_sr=target_sr)
        return audio, sr

    def upload_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        bucket: str,
        key: str,
    ) -> str:
        """Upload numpy audio array to MinIO. Returns the object key."""
        from app.utils.audio import audio_to_bytes

        audio_bytes = audio_to_bytes(audio, sample_rate)
        audio_buffer = io.BytesIO(audio_bytes)
        audio_buffer.seek(0)

        client = self._get_client()

        # Ensure bucket exists
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)

        client.put_object(
            bucket_name=bucket,
            object_name=key,
            data=audio_buffer,
            length=len(audio_bytes),
            content_type="audio/wav",
        )
        log.debug("Audio uploaded to MinIO", bucket=bucket, key=key)
        return key

    def get_presigned_url(self, bucket: str, key: str, expiry_hours: int = 1) -> str:
        """Generate a time-limited pre-signed download URL."""
        from datetime import timedelta
        client = self._get_client()
        url = client.presigned_get_object(
            bucket_name=bucket,
            object_name=key,
            expires=timedelta(hours=expiry_hours),
        )
        return url


def _get_storage() -> AudioStorageManager:
    from app.config import settings
    return AudioStorageManager(
        endpoint=settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main Celery Task
# ─────────────────────────────────────────────────────────────────────────────

@celery_app.task(
    name="app.tasks.voice_clone.clone_voice_task",
    bind=True,
    max_retries=2,
    default_retry_delay=10,
    queue="synthesis",
    track_started=True,
)
def clone_voice_task(
    self,
    job_id: str,
    input_audio_key: str,
    text: str,
    target_accent: str,
    blend_accent: str | None = None,
    blend_ratio: float = 0.5,
    accent_intensity: float = 1.0,
    top_k_references: int = 6,
    language: str = "en",
) -> dict:
    """
    Main Celery task: runs the full voice cloning pipeline.

    This function runs inside the Celery worker process (separate from FastAPI).
    It:
      1. Updates DB job status at each pipeline stage
      2. Publishes real-time progress to Redis pub/sub
      3. Downloads input audio from MinIO
      4. Runs VoiceCloningPipeline.clone()
      5. Uploads output audio to MinIO
      6. Marks job SUCCESS/FAILED in DB

    Returns:
        Dict with job result summary (also stored in Celery result backend).
    """
    from app.config import settings

    publisher = ProgressPublisher(job_id, settings.redis_url)
    storage = _get_storage()

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _update_db(status: str, progress: float, step: str, **kwargs):
        """Synchronously update DB from inside Celery task (sync SQLAlchemy)."""
        try:
            _sync_update_job(job_id, status=status, progress=progress, current_step=step, **kwargs)
        except Exception as exc:
            log.warning("DB update failed (non-fatal)", error=str(exc))

    def _progress(status: str, progress: float, message: str):
        publisher.publish(status, progress, message)
        _update_db(status, progress, message)
        log.info("Task progress", job_id=job_id, status=status, progress=progress)

    # ── Start ──────────────────────────────────────────────────────────────────
    log.info(
        "Clone task started",
        job_id=job_id,
        accent=target_accent,
        celery_task_id=self.request.id,
    )
    _update_db("PREPROCESSING", 0.0, "Starting...", celery_task_id=self.request.id)

    try:
        # ── Step 1: Download input audio from MinIO ────────────────────────────
        _progress("PREPROCESSING", 0.05, "Loading audio from storage...")
        audio, sample_rate = storage.download_audio(
            bucket=settings.minio_bucket_input,
            key=input_audio_key,
            target_sr=22050,
        )
        log.debug("Input audio downloaded", duration_s=round(len(audio) / sample_rate, 2))

        # ── Step 2: Get pipeline (pre-loaded in worker_process_init) ──────────
        _progress("PREPROCESSING", 0.10, "Initializing pipeline...")
        pipeline = _get_or_init_pipeline()

        # ── Step 3: Build progress callback that relays to Redis ──────────────
        def progress_callback(message: str, progress_fraction: float):
            # Map pipeline internal progress to overall task progress (0.15 → 0.85)
            overall = 0.15 + progress_fraction * 0.70
            stage = _progress_to_stage(progress_fraction)
            publisher.publish(stage, overall, message)

        pipeline._progress_callback = progress_callback

        # ── Step 4: Run the pipeline ──────────────────────────────────────────
        _progress("RETRIEVING", 0.20, "Retrieving accent references...")
        from app.inference.pipeline import CloningRequest

        request = CloningRequest(
            text=text,
            source_audio=audio,
            source_sample_rate=sample_rate,
            target_accent=target_accent,
            blend_accent=blend_accent,
            blend_ratio=blend_ratio,
            accent_intensity=accent_intensity,
            top_k_references=top_k_references,
            language=language,
            request_id=job_id,
        )

        result = pipeline.clone(request)

        if not result.success:
            raise RuntimeError(result.error or "Pipeline returned no audio")

        # ── Step 5: Upload output audio to MinIO ──────────────────────────────
        _progress("POSTPROCESSING", 0.88, "Saving synthesized audio...")
        output_key = f"outputs/{job_id}/synthesized.wav"
        storage.upload_audio(
            audio=result.audio,
            sample_rate=result.sample_rate,
            bucket=settings.minio_bucket_output,
            key=output_key,
        )

        # ── Step 6: Generate pre-signed URL ───────────────────────────────────
        output_url = storage.get_presigned_url(
            bucket=settings.minio_bucket_output,
            key=output_key,
            expiry_hours=1,
        )

        # ── Step 7: Mark SUCCESS in DB ────────────────────────────────────────
        _sync_complete_job(
            job_id=job_id,
            output_audio_key=output_key,
            output_audio_url=output_url,
            speaker_similarity=result.speaker_similarity,
            output_duration_s=result.duration_s,
            num_references_used=result.num_references,
            timings=result.timings,
        )

        # ── Step 8: Publish final success event ───────────────────────────────
        publisher.publish(
            status="SUCCESS",
            progress=1.0,
            message="Synthesis complete",
        )
        # Also publish the audio URL in the final event
        import redis as redis_lib
        r = redis_lib.from_url(settings.redis_url, decode_responses=True)
        r.publish(
            f"job_progress:{job_id}",
            json.dumps({
                "job_id": job_id,
                "status": "SUCCESS",
                "progress": 1.0,
                "message": "Synthesis complete",
                "output_audio_url": output_url,
                "metrics": {
                    "speaker_similarity": result.speaker_similarity,
                    "output_duration_s": result.duration_s,
                    "timings": result.timings,
                },
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }),
        )

        log.info(
            "Clone task completed successfully",
            job_id=job_id,
            duration_s=result.duration_s,
            similarity=result.speaker_similarity,
        )

        return {
            "job_id": job_id,
            "status": "SUCCESS",
            "output_audio_url": output_url,
            "metrics": {
                "speaker_similarity": result.speaker_similarity,
                "output_duration_s": result.duration_s,
            },
        }

    except Exception as exc:
        error_msg = str(exc)
        log.error("Clone task failed", job_id=job_id, error=error_msg, exc_info=True)

        # Publish failure event
        publisher.publish("FAILED", 0.0, f"Error: {error_msg[:200]}")

        # Mark FAILED in DB
        _sync_fail_job(job_id, error_msg)

        # Retry on transient errors (e.g., MinIO temporarily down)
        if _is_retryable_error(exc) and self.request.retries < self.max_retries:
            log.info("Retrying task", job_id=job_id, attempt=self.request.retries + 1)
            raise self.retry(exc=exc, countdown=10 * (self.request.retries + 1))

        # Re-raise to mark Celery task as FAILURE
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Private Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_or_init_pipeline():
    """Get or initialize the pipeline singleton inside the worker process."""
    from app.inference.pipeline import get_pipeline, initialize_pipeline
    try:
        return get_pipeline()
    except RuntimeError:
        # Worker didn't pre-load in worker_process_init — initialize now
        from app.config import settings
        from app.vector_store.client import QdrantAccentStore
        store = QdrantAccentStore.connect(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection_name,
        )
        return initialize_pipeline(store=store, warmup=True)


def _progress_to_stage(progress: float) -> str:
    """Map pipeline internal progress fraction to human-readable stage name."""
    if progress < 0.15:
        return "PREPROCESSING"
    elif progress < 0.30:
        return "RETRIEVING"
    elif progress < 0.90:
        return "SYNTHESIZING"
    else:
        return "POSTPROCESSING"


def _is_retryable_error(exc: Exception) -> bool:
    """Determine if an error is transient and worth retrying."""
    retryable = (ConnectionError, TimeoutError, OSError)
    return isinstance(exc, retryable) or "timeout" in str(exc).lower()


# ── Synchronous DB helpers for Celery (Celery is sync, SQLAlchemy async) ──────
# We use a dedicated sync SQLAlchemy connection for task-level DB updates.
# This avoids running an event loop inside Celery tasks.

def _get_sync_db():
    """Create a synchronous SQLAlchemy session for use inside Celery tasks."""
    from app.config import settings
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    # Convert async URL to sync URL
    sync_url = settings.postgres_url.replace("postgresql+asyncpg://", "postgresql://")
    engine = create_engine(sync_url, pool_size=5, max_overflow=2)
    Session = sessionmaker(bind=engine)
    return Session()


def _sync_update_job(job_id: str, **kwargs) -> None:
    """Synchronous job status update for Celery tasks."""
    from app.db.models import SynthesisJob
    from sqlalchemy import update

    db = _get_sync_db()
    try:
        db.execute(update(SynthesisJob).where(SynthesisJob.id == job_id).values(**kwargs))
        db.commit()
    except Exception as exc:
        db.rollback()
        log.warning("Sync DB update failed", error=str(exc))
    finally:
        db.close()


def _sync_complete_job(job_id: str, **kwargs) -> None:
    """Synchronous job completion for Celery tasks."""
    from app.db.models import SynthesisJob, JobStatus
    from sqlalchemy import update

    db = _get_sync_db()
    try:
        db.execute(
            update(SynthesisJob)
            .where(SynthesisJob.id == job_id)
            .values(
                status=JobStatus.SUCCESS.value,
                progress=1.0,
                current_step="Complete",
                completed_at=datetime.now(timezone.utc),
                **kwargs,
            )
        )
        db.commit()
    except Exception as exc:
        db.rollback()
        log.error("Sync complete_job failed", error=str(exc))
    finally:
        db.close()


def _sync_fail_job(job_id: str, error_message: str) -> None:
    """Synchronous job failure recording for Celery tasks."""
    from app.db.models import SynthesisJob, JobStatus
    from sqlalchemy import update

    db = _get_sync_db()
    try:
        db.execute(
            update(SynthesisJob)
            .where(SynthesisJob.id == job_id)
            .values(
                status=JobStatus.FAILED.value,
                error_message=error_message[:1000],
                completed_at=datetime.now(timezone.utc),
                retry_count=SynthesisJob.retry_count + 1,
            )
        )
        db.commit()
    except Exception as exc:
        db.rollback()
        log.error("Sync fail_job failed", error=str(exc))
    finally:
        db.close()
