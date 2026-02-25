"""
config.py — Centralized Configuration Management
=================================================
Single source of truth for all system settings.
Loaded from .env file with type-safety via Pydantic Settings.

Usage:
    from app.config import settings
    print(settings.qdrant_url)
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class DeviceMode(str, Enum):
    CPU = "cpu"
    MPS = "mps"       # Apple Silicon (limited support, fallback to CPU for TTS)
    CUDA = "cuda"


class TTSBackend(str, Enum):
    XTTS_V2 = "xtts_v2"
    STYLETTS2 = "styletts2"
    KOKORO = "kokoro"


class AccentEncoderModel(str, Enum):
    HUBERT_LARGE = "facebook/hubert-large-ls960-ft"
    WAV2VEC2_LARGE = "facebook/wav2vec2-large-xlsr-53"
    WAVLM_LARGE = "microsoft/wavlm-large"


# ─────────────────────────────────────────────────────────────────────────────
# Base Paths
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent  # backend root
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    app_name: str = "Accent Voice Cloning System"
    app_version: str = "1.0.0"
    environment: Environment = Environment.DEVELOPMENT
    debug: bool = False
    secret_key: str = Field(..., description="JWT signing secret — MUST be set in .env")
    api_prefix: str = "/api/v1"
    allowed_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # ── Device ───────────────────────────────────────────────────────────────
    device_mode: DeviceMode = DeviceMode.CPU
    # Note: XTTS v2 hangs on MPS; we always force CPU for TTS models.
    # HuBERT/Wav2Vec2 can run on MPS for feature extraction.

    # ── TTS Model ────────────────────────────────────────────────────────────
    tts_backend: TTSBackend = TTSBackend.XTTS_V2
    tts_model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    tts_model_cache_dir: Path = MODELS_DIR / "tts"
    tts_language: str = "en"
    # XTTS: number of reference audio clips fed per synthesis request
    tts_max_reference_clips: int = Field(default=5, ge=1, le=15)
    tts_gpt_cond_len: int = 6        # seconds of conditioning audio to use
    tts_temperature: float = 0.75
    tts_repetition_penalty: float = 5.0
    tts_top_k: int = 50
    tts_top_p: float = 0.85

    # ── Speaker Encoder ───────────────────────────────────────────────────────
    speaker_encoder_source: str = "speechbrain/spkrec-ecapa-voxceleb"
    speaker_encoder_cache_dir: Path = MODELS_DIR / "speaker_encoder"
    speaker_embedding_dim: int = 192

    # ── Accent Encoder (Feature Extraction for RAG) ────────────────────────
    accent_encoder_model: AccentEncoderModel = AccentEncoderModel.HUBERT_LARGE
    accent_encoder_cache_dir: Path = MODELS_DIR / "accent_encoder"
    accent_embedding_dim: int = 1024   # HuBERT-Large hidden size
    accent_encoder_layer: int = 18     # Which transformer layer to extract from (best for accent)

    # ── Qdrant Vector Store ───────────────────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_api_key: Optional[str] = None
    qdrant_use_grpc: bool = False
    qdrant_collection_name: str = "accent_embeddings"
    qdrant_timeout: float = 30.0
    # RAG retrieval
    rag_top_k: int = Field(default=8, ge=1, le=20)
    rag_score_threshold: float = 0.70    # Minimum cosine similarity to include

    # ── L2 Arctic Dataset ────────────────────────────────────────────────────
    l2arctic_root: Path = DATA_DIR / "l2arctic"
    l2arctic_sample_rate: int = 22050   # Resample to this during indexing
    # Mapping from L2 Arctic speaker IDs to accent labels (full dataset)
    l2arctic_speaker_accent_map: dict[str, str] = {
        # Arabic L1
        "ABA": "arabic", "YBAA": "arabic", "ZHAA": "arabic",
        # Hindi L1
        "ASI": "hindi", "RRBI": "hindi", "SVBI": "hindi",
        # Korean L1
        "HJK": "korean", "HKK": "korean", "YDCK": "korean", "YKWK": "korean",
        # Mandarin L1
        "BWC": "mandarin", "LXC": "mandarin", "NCC": "mandarin", "TXHC": "mandarin",
        # Spanish L1
        "ERMS": "spanish", "MBMPS": "spanish",
        # Vietnamese L1
        "PNV": "vietnamese", "THV": "vietnamese", "TLV": "vietnamese",
        # Native English baselines (supplement from VCTK or LJSpeech)
        "NJS": "american", "TNI": "american",
    }

    # ── Audio Processing ──────────────────────────────────────────────────────
    audio_sample_rate: int = 22050
    audio_max_duration_seconds: float = 30.0
    audio_min_duration_seconds: float = 2.0
    audio_max_file_size_mb: float = 50.0
    vad_aggressiveness: int = Field(default=2, ge=0, le=3)  # 0=lenient, 3=aggressive
    noise_reduction_stationary: bool = True
    loudness_target_lufs: float = -23.0    # EBU R128 broadcast standard

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    redis_result_ttl_seconds: int = 3600   # Keep job results for 1 hour

    # ── MinIO / S3 File Storage ───────────────────────────────────────────────
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket_input: str = "voice-inputs"
    minio_bucket_output: str = "voice-outputs"
    minio_secure: bool = False
    audio_output_url_expiry_seconds: int = 3600

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    postgres_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/voiceclone"
    postgres_pool_size: int = 20
    postgres_max_overflow: int = 10

    # ── Celery ───────────────────────────────────────────────────────────────
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_timeout_seconds: int = 300
    celery_worker_concurrency: int = 2

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    rate_limit_requests_per_minute: int = 20
    rate_limit_burst: int = 5

    # ── Monitoring ────────────────────────────────────────────────────────────
    enable_metrics: bool = True
    log_level: str = "INFO"

    # ─────────────────────────────────────────────────────────────────────────
    # Validators
    # ─────────────────────────────────────────────────────────────────────────

    @field_validator("l2arctic_root", "tts_model_cache_dir", mode="before")
    @classmethod
    def create_dirs(cls, v: Any) -> Path:
        path = Path(v)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @field_validator("device_mode", mode="before")
    @classmethod
    def auto_detect_device(cls, v: Any) -> DeviceMode:
        """Auto-detect best available device if not explicitly set."""
        if v:
            return v
        try:
            import torch
            if torch.cuda.is_available():
                return DeviceMode.CUDA
            if torch.backends.mps.is_available():
                return DeviceMode.MPS
        except ImportError:
            pass
        return DeviceMode.CPU

    @model_validator(mode="after")
    def validate_paths(self) -> "Settings":
        """Ensure all required model cache dirs exist."""
        for dir_path in [
            self.tts_model_cache_dir,
            self.speaker_encoder_cache_dir,
            self.accent_encoder_cache_dir,
            LOGS_DIR,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)
        return self

    # ─────────────────────────────────────────────────────────────────────────
    # Computed Properties
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        return self.environment == Environment.DEVELOPMENT

    @property
    def tts_device(self) -> str:
        """XTTS v2 hangs on MPS — always use CPU for synthesis."""
        return "cpu"

    @property
    def encoder_device(self) -> str:
        """HuBERT/Wav2Vec2 can run on MPS for faster feature extraction."""
        return self.device_mode.value

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def accent_labels(self) -> list[str]:
        """Unique accent labels from speaker map."""
        return sorted(set(self.l2arctic_speaker_accent_map.values()))

    @property
    def speakers_by_accent(self) -> dict[str, list[str]]:
        """Inverted index: accent → list of speaker IDs."""
        result: dict[str, list[str]] = {}
        for speaker, accent in self.l2arctic_speaker_accent_map.items():
            result.setdefault(accent, []).append(speaker)
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Singleton accessor — import this everywhere
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
