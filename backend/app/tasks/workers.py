"""
tasks/workers.py — Celery Application Configuration
=====================================================
Creates and configures the Celery app that runs voice cloning jobs
as async background tasks. The Celery worker runs in a separate process
from the FastAPI server.

Architecture:
  FastAPI server  →  Redis (broker)  →  Celery Worker  →  Redis (result backend)
  (receives HTTP)    (job queue)        (runs pipeline)    (stores job result)

Why Celery + Redis instead of FastAPI BackgroundTasks?
  - FastAPI BackgroundTasks die if the server restarts mid-task
  - Celery workers can be scaled horizontally (add more workers = more parallel jobs)
  - Redis broker persists tasks — if worker crashes, task is re-queued
  - Built-in retry logic, task routing, and rate limiting
  - Real-time task state visible via Flower monitoring UI

Mac CPU note:
  concurrency=2 means 2 jobs run in parallel on Mac.
  Each XTTS v2 synthesis takes ~25s of CPU time.
  So throughput = ~2 jobs / 30 seconds = ~4 jobs/minute per worker.

Start the worker:
  celery -A app.tasks.workers worker --concurrency=2 --loglevel=info
  
Monitor with Flower:
  pip install flower
  celery -A app.tasks.workers flower --port=5555
"""

from __future__ import annotations

from celery import Celery
from celery.signals import worker_process_init, worker_process_shutdown
from kombu import Queue

from app.utils.logging import get_logger

log = get_logger(__name__)


def create_celery_app() -> Celery:
    """
    Factory function that creates and configures the Celery application.
    Import `celery_app` directly — don't call this function directly.
    """
    from app.config import settings

    app = Celery(
        "accent_voice_cloning",
        broker=settings.celery_broker_url,
        backend=settings.celery_result_backend,
        include=["app.tasks.voice_clone"],  # Auto-discover tasks in this module
    )

    app.conf.update(
        # ── Serialization ─────────────────────────────────────────────────────
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        # ── Timeouts ──────────────────────────────────────────────────────────
        # Hard limit: kill task if it runs longer than this (300s = 5 min)
        task_time_limit=settings.celery_task_timeout_seconds,
        # Soft limit: raise SoftTimeLimitExceeded exception first (allows cleanup)
        task_soft_time_limit=settings.celery_task_timeout_seconds - 30,
        # ── Result Backend ────────────────────────────────────────────────────
        result_expires=settings.redis_result_ttl_seconds,
        # ── Reliability ───────────────────────────────────────────────────────
        # Acknowledge task ONLY after it completes (not on receipt)
        # This prevents task loss if worker crashes mid-execution
        task_acks_late=True,
        # If worker dies mid-task, put task back on queue
        task_reject_on_worker_lost=True,
        # ── Concurrency ───────────────────────────────────────────────────────
        worker_concurrency=settings.celery_worker_concurrency,
        # Use prefork (process-based) — safer for PyTorch models than threads
        worker_pool="prefork",
        # Don't prefetch more tasks than we can handle concurrently
        # (prevents one worker hoarding all queue items)
        worker_prefetch_multiplier=1,
        # ── Task Routing ──────────────────────────────────────────────────────
        # Route synthesis tasks to the 'synthesis' queue (allows dedicated workers later)
        task_routes={
            "app.tasks.voice_clone.clone_voice_task": {"queue": "synthesis"},
        },
        task_queues=[
            Queue("synthesis"),
            Queue("default"),
        ],
        task_default_queue="default",
        # ── Monitoring ────────────────────────────────────────────────────────
        worker_send_task_events=True,
        task_send_sent_event=True,
        # ── Timezone ──────────────────────────────────────────────────────────
        timezone="UTC",
        enable_utc=True,
    )

    return app


# Module-level Celery app — imported by tasks and by the CLI
celery_app = create_celery_app()


# ─────────────────────────────────────────────────────────────────────────────
# Worker Lifecycle Signals
# ─────────────────────────────────────────────────────────────────────────────

@worker_process_init.connect
def on_worker_process_init(**kwargs) -> None:
    """
    Called when each Celery worker process starts.
    We pre-load all ML models here so the first task doesn't pay the cold-start cost.
    This runs inside the worker process (not the main process).
    """
    log.info("Worker process starting — pre-loading models...")
    try:
        from app.config import settings
        from app.vector_store.client import QdrantAccentStore
        from app.inference.pipeline import initialize_pipeline

        store = QdrantAccentStore.connect(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection_name,
        )
        # warmup=True pre-loads XTTS v2 + HuBERT + ECAPA-TDNN into memory
        initialize_pipeline(store=store, warmup=True)
        log.info("Worker models pre-loaded successfully")
    except Exception as exc:
        # Don't crash the worker — let it start and fail on first task instead
        log.error("Worker model pre-load failed", error=str(exc))


@worker_process_shutdown.connect
def on_worker_process_shutdown(**kwargs) -> None:
    """Called when a worker process is shutting down. Clean up resources."""
    log.info("Worker process shutting down")
