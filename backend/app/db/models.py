"""
db/models.py — SQLAlchemy ORM Models
=====================================
Defines all database tables for the voice cloning system.

Tables:
  - synthesis_jobs: Tracks every voice cloning request from submission to completion
  - accent_catalog: Stores metadata about available accents (populated from Qdrant distribution)
  - usage_analytics: Aggregated daily usage metrics per accent

Why these tables?
  - synthesis_jobs: The API is async. When a user submits a cloning request, they get
    a job_id back immediately. The job status is polled or streamed via WebSocket.
    The DB is the source of truth for job state — Celery can fail and restart, and the
    DB still has the correct state.
  - accent_catalog: Provides fast accent listing without querying Qdrant on every GET /accents.
  - usage_analytics: Powers the analytics dashboard — which accents are most popular,
    peak usage times, average synthesis latency over time.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum as PyEnum

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class JobStatus(str, PyEnum):
    QUEUED        = "QUEUED"
    PREPROCESSING = "PREPROCESSING"
    RETRIEVING    = "RETRIEVING"
    SYNTHESIZING  = "SYNTHESIZING"
    POSTPROCESSING = "POSTPROCESSING"
    SUCCESS       = "SUCCESS"
    FAILED        = "FAILED"
    CANCELLED     = "CANCELLED"


# ─────────────────────────────────────────────────────────────────────────────
# SynthesisJob
# ─────────────────────────────────────────────────────────────────────────────

class SynthesisJob(Base):
    """
    Tracks every voice cloning synthesis request.

    Lifecycle:
      POST /voice/clone → job created with QUEUED status
      Celery worker picks it up → status progresses through pipeline stages
      SUCCESS: audio_output_url set, metrics populated
      FAILED:  error_message set, retry_count incremented

    The input_audio_url and output_audio_url point to MinIO object storage.
    The job payload (text, accent, settings) is stored in JSON for full auditability.
    """

    __tablename__ = "synthesis_jobs"

    # Primary key — UUID sent back to client as job_id
    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    # ── Status Tracking ────────────────────────────────────────────────────────
    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=JobStatus.QUEUED.value,
        index=True,
    )
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    current_step: Mapped[str] = mapped_column(String(100), nullable=True)

    # ── Celery Task Reference ──────────────────────────────────────────────────
    celery_task_id: Mapped[str] = mapped_column(String(100), nullable=True, index=True)

    # ── Request Parameters (stored for reproducibility and debugging) ──────────
    text: Mapped[str] = mapped_column(Text, nullable=False)
    target_accent: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    blend_accent: Mapped[str] = mapped_column(String(50), nullable=True)
    blend_ratio: Mapped[float] = mapped_column(Float, nullable=True, default=0.5)
    accent_intensity: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="en")
    top_k_references: Mapped[int] = mapped_column(Integer, nullable=False, default=6)

    # ── File References (MinIO object keys) ───────────────────────────────────
    input_audio_key: Mapped[str] = mapped_column(String(500), nullable=True)
    output_audio_key: Mapped[str] = mapped_column(String(500), nullable=True)
    # Pre-signed URL (expires after 1 hour — regenerated on GET /jobs/{id})
    output_audio_url: Mapped[str] = mapped_column(String(2000), nullable=True)

    # ── Quality Metrics (populated on SUCCESS) ────────────────────────────────
    speaker_similarity: Mapped[float] = mapped_column(Float, nullable=True)
    output_duration_s: Mapped[float] = mapped_column(Float, nullable=True)
    num_references_used: Mapped[int] = mapped_column(Integer, nullable=True)

    # ── Timing Breakdown (JSON) ────────────────────────────────────────────────
    # { "preprocess_s": 1.2, "retrieval_s": 0.08, "synthesis_s": 22.3, ... }
    timings: Mapped[dict] = mapped_column(JSON, nullable=True)

    # ── Error Information ─────────────────────────────────────────────────────
    error_message: Mapped[str] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # ── Client / Session Info ─────────────────────────────────────────────────
    client_ip: Mapped[str] = mapped_column(String(45), nullable=True)  # IPv4 or IPv6
    user_agent: Mapped[str] = mapped_column(String(500), nullable=True)
    session_id: Mapped[str] = mapped_column(String(100), nullable=True, index=True)

    # ── Timestamps ────────────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<SynthesisJob id={self.id[:8]}... status={self.status} accent={self.target_accent}>"

    @property
    def duration_seconds(self) -> float | None:
        """Total wall-clock time from start to completion."""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    def to_dict(self) -> dict:
        """Serialize to dict for API responses."""
        return {
            "job_id": self.id,
            "status": self.status,
            "progress": self.progress,
            "current_step": self.current_step,
            "target_accent": self.target_accent,
            "blend_accent": self.blend_accent,
            "blend_ratio": self.blend_ratio,
            "text": self.text,
            "output_audio_url": self.output_audio_url,
            "metrics": {
                "speaker_similarity": self.speaker_similarity,
                "output_duration_s": self.output_duration_s,
                "num_references_used": self.num_references_used,
                "timings": self.timings,
            } if self.status == JobStatus.SUCCESS.value else None,
            "error": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_s": self.duration_seconds,
        }


# ─────────────────────────────────────────────────────────────────────────────
# AccentCatalog
# ─────────────────────────────────────────────────────────────────────────────

class AccentCatalog(Base):
    """
    Stores metadata about each accent available in the system.
    Populated by a startup script that queries Qdrant distribution.

    This avoids hitting Qdrant on every GET /accents request —
    the catalog is a fast Postgres lookup instead.
    """

    __tablename__ = "accent_catalog"

    id: Mapped[str] = mapped_column(String(50), primary_key=True)  # e.g. "hindi"
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)  # "Hindi English"
    region: Mapped[str] = mapped_column(String(100), nullable=True)  # "South Asia"
    l1_language: Mapped[str] = mapped_column(String(100), nullable=True)  # "Hindi"
    # Number of reference clips indexed in Qdrant
    clip_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Speaker IDs from L2 Arctic for this accent (JSON list)
    speaker_ids: Mapped[list] = mapped_column(JSON, nullable=True)
    # Sample audio URLs for UI preview (JSON list of MinIO pre-signed URLs)
    sample_audio_urls: Mapped[list] = mapped_column(JSON, nullable=True)
    # Flag to hide accent from UI (e.g., if insufficient data)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Emoji flag or icon identifier for UI
    flag_emoji: Mapped[str] = mapped_column(String(10), nullable=True)
    # World map coordinates for the accent map visualization
    map_lat: Mapped[float] = mapped_column(Float, nullable=True)
    map_lng: Mapped[float] = mapped_column(Float, nullable=True)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "region": self.region,
            "l1_language": self.l1_language,
            "clip_count": self.clip_count,
            "speaker_ids": self.speaker_ids or [],
            "sample_audio_urls": self.sample_audio_urls or [],
            "is_active": self.is_active,
            "flag_emoji": self.flag_emoji,
            "coordinates": {"lat": self.map_lat, "lng": self.map_lng}
            if self.map_lat is not None else None,
        }


# ─────────────────────────────────────────────────────────────────────────────
# UsageAnalytics
# ─────────────────────────────────────────────────────────────────────────────

class UsageAnalytics(Base):
    """
    Daily aggregated usage metrics per accent.
    Written by a background task that aggregates synthesis_jobs daily.
    Powers the analytics dashboard in the frontend.
    """

    __tablename__ = "usage_analytics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    accent: Mapped[str] = mapped_column(String(50), nullable=False, index=True)

    # Job counts
    total_jobs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    successful_jobs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_jobs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Quality metrics (averages over the day)
    avg_speaker_similarity: Mapped[float] = mapped_column(Float, nullable=True)
    avg_synthesis_latency_s: Mapped[float] = mapped_column(Float, nullable=True)
    avg_output_duration_s: Mapped[float] = mapped_column(Float, nullable=True)

    def to_dict(self) -> dict:
        return {
            "date": self.date.isoformat(),
            "accent": self.accent,
            "total_jobs": self.total_jobs,
            "successful_jobs": self.successful_jobs,
            "failed_jobs": self.failed_jobs,
            "success_rate": round(self.successful_jobs / max(self.total_jobs, 1), 3),
            "avg_speaker_similarity": self.avg_speaker_similarity,
            "avg_synthesis_latency_s": self.avg_synthesis_latency_s,
        }
