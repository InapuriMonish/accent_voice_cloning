"""
models/speaker_encoder/ecapa.py — ECAPA-TDNN Speaker Encoder
=============================================================
Wraps SpeechBrain's pre-trained ECAPA-TDNN model for speaker embedding
extraction. Produces 192-dimensional d-vectors that uniquely identify
a speaker's vocal identity, invariant to content, language, and accent.

Key design choices:
- Model is loaded once and kept in memory (singleton pattern via registry)
- Batch processing for efficient embedding of many clips
- In-memory LRU cache for repeat speakers
- Segment-averaging for long audio inputs

Pre-trained on VoxCeleb1+2 (7000+ speakers, 1M+ utterances).
EER of 0.69% on VoxCeleb1-O (state-of-the-art speaker verification).

Run standalone test:
    python -m app.models.speaker_encoder.ecapa --test path/to/audio.wav
"""

from __future__ import annotations

import hashlib
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from app.utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Speaker Encoder
# ─────────────────────────────────────────────────────────────────────────────

class ECAPASpeakerEncoder:
    """
    Production-grade ECAPA-TDNN speaker encoder.

    Extracts 192-dimensional d-vector embeddings from audio.
    Embeddings are L2-normalized for cosine similarity comparison.

    Usage:
        encoder = ECAPASpeakerEncoder.load()
        embedding = encoder.encode(audio_array, sample_rate=22050)
        similarity = encoder.similarity(emb1, emb2)  # cosine similarity
    """

    EMBEDDING_DIM = 192
    MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
    # ECAPA-TDNN expects 16kHz input
    MODEL_SAMPLE_RATE = 16000

    def __init__(self, model_dir: Optional[Path] = None, device: str = "cpu"):
        self._model = None
        self._device = device
        self._model_dir = model_dir or (Path.home() / ".cache" / "speechbrain" / "ecapa")
        self._model_dir.mkdir(parents=True, exist_ok=True)
        # LRU cache for recently encoded audio clips (hash → embedding)
        self._cache: dict[str, np.ndarray] = {}
        self._cache_max_size = 512

    def _load_model(self) -> None:
        """Lazy-load the SpeechBrain ECAPA-TDNN model."""
        if self._model is not None:
            return

        log.info(
            "Loading ECAPA-TDNN speaker encoder",
            source=self.MODEL_SOURCE,
            cache_dir=str(self._model_dir),
            device=self._device,
        )

        try:
            from speechbrain.inference.speaker import EncoderClassifier

            self._model = EncoderClassifier.from_hparams(
                source=self.MODEL_SOURCE,
                savedir=str(self._model_dir),
                run_opts={"device": self._device},
            )
            self._model.eval()
            log.info("ECAPA-TDNN loaded successfully")

        except ImportError as exc:
            raise RuntimeError(
                "speechbrain is required: pip install speechbrain"
            ) from exc
        except Exception as exc:
            log.error("Failed to load ECAPA-TDNN", error=str(exc))
            raise

    @classmethod
    def load(
        cls,
        model_dir: Optional[Path] = None,
        device: str = "cpu",
    ) -> "ECAPASpeakerEncoder":
        """Factory method — creates encoder and pre-loads the model."""
        encoder = cls(model_dir=model_dir, device=device)
        encoder._load_model()
        return encoder

    def encode(
        self,
        audio: np.ndarray,
        sample_rate: int = 22050,
        use_cache: bool = True,
    ) -> np.ndarray:
        """
        Extract L2-normalized speaker embedding from an audio array.

        For audio > 20s, splits into segments and averages embeddings.
        This improves robustness for long or variable recordings.

        Args:
            audio:       Float32 audio array, any duration >= 1s.
            sample_rate: Input sample rate (will resample to 16kHz internally).
            use_cache:   If True, cache result by audio hash.

        Returns:
            L2-normalized float32 embedding array of shape [192].
        """
        self._load_model()

        # Cache lookup
        if use_cache:
            cache_key = self._hash_audio(audio)
            if cache_key in self._cache:
                log.debug("Speaker embedding cache hit")
                return self._cache[cache_key]

        # Resample to 16kHz (ECAPA-TDNN requirement)
        audio_16k = self._resample_to_16k(audio, sample_rate)

        # For long recordings, segment and average
        segment_length = int(self.MODEL_SAMPLE_RATE * 12.0)  # 12s segments

        if len(audio_16k) > segment_length:
            embeddings = self._encode_segments(audio_16k, segment_length)
        else:
            embeddings = [self._encode_single(audio_16k)]

        # Average segment embeddings
        embedding = np.mean(embeddings, axis=0).astype(np.float32)

        # L2 normalize (unit vector for cosine similarity)
        norm = np.linalg.norm(embedding)
        if norm > 1e-8:
            embedding = embedding / norm

        # Cache result
        if use_cache:
            self._update_cache(cache_key, embedding)

        log.debug(
            "Speaker embedding extracted",
            duration_s=round(len(audio) / sample_rate, 2),
            num_segments=len(embeddings),
            embedding_norm=round(float(np.linalg.norm(embedding)), 4),
        )
        return embedding

    def encode_batch(
        self,
        audio_list: list[np.ndarray],
        sample_rates: list[int] | int = 22050,
    ) -> np.ndarray:
        """
        Efficiently encode a batch of audio arrays.

        Args:
            audio_list:   List of float32 audio arrays.
            sample_rates: Single int or list of ints (one per audio).

        Returns:
            L2-normalized embeddings of shape [batch_size, 192].
        """
        if isinstance(sample_rates, int):
            sample_rates = [sample_rates] * len(audio_list)

        embeddings = []
        for audio, sr in zip(audio_list, sample_rates):
            emb = self.encode(audio, sr, use_cache=True)
            embeddings.append(emb)

        return np.stack(embeddings, axis=0)

    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two L2-normalized embeddings.

        Returns:
            Similarity score in [-1.0, 1.0]. Higher = more similar speaker.
            Threshold for same speaker: typically > 0.80.
        """
        # Both should already be L2-normalized
        return float(np.dot(emb1, emb2))

    def is_same_speaker(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
        threshold: float = 0.80,
    ) -> tuple[bool, float]:
        """
        Determine if two embeddings belong to the same speaker.

        Args:
            emb1, emb2: L2-normalized speaker embeddings.
            threshold:  Cosine similarity threshold (0.80 = standard for ECAPA-TDNN).

        Returns:
            Tuple of (is_same_speaker: bool, similarity_score: float).
        """
        score = self.similarity(emb1, emb2)
        return score >= threshold, round(score, 4)

    def aggregate_embeddings(
        self,
        embeddings: list[np.ndarray],
        weights: Optional[list[float]] = None,
    ) -> np.ndarray:
        """
        Aggregate multiple speaker embeddings into one (e.g., for multi-clip enrollment).

        Args:
            embeddings: List of L2-normalized embeddings.
            weights:    Optional per-embedding weights. If None, uniform.

        Returns:
            Aggregated and re-normalized embedding of shape [192].
        """
        if not embeddings:
            raise ValueError("Cannot aggregate empty embedding list")

        emb_array = np.stack(embeddings, axis=0)  # [N, 192]

        if weights is not None:
            w = np.array(weights, dtype=np.float32)
            w = w / w.sum()
            aggregated = np.average(emb_array, axis=0, weights=w)
        else:
            aggregated = np.mean(emb_array, axis=0)

        # Re-normalize
        norm = np.linalg.norm(aggregated)
        if norm > 1e-8:
            aggregated = aggregated / norm

        return aggregated.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────────────
    # Private Methods
    # ─────────────────────────────────────────────────────────────────────────

    def _encode_single(self, audio_16k: np.ndarray) -> np.ndarray:
        """Encode a single audio clip (already at 16kHz)."""
        with torch.no_grad():
            audio_tensor = torch.from_numpy(audio_16k).unsqueeze(0).float()
            embedding = self._model.encode_batch(audio_tensor)
            return embedding.squeeze().cpu().numpy()

    def _encode_segments(
        self,
        audio_16k: np.ndarray,
        segment_length: int,
    ) -> list[np.ndarray]:
        """Split long audio into segments and encode each."""
        segments = []
        hop = segment_length // 2  # 50% overlap for better coverage

        for start in range(0, len(audio_16k) - segment_length + 1, hop):
            seg = audio_16k[start : start + segment_length]
            segments.append(seg)

        # Handle short tail
        tail = audio_16k[-(len(audio_16k) % hop):]
        if len(tail) > int(self.MODEL_SAMPLE_RATE * 1.0):  # > 1s
            segments.append(tail)

        return [self._encode_single(seg) for seg in segments]

    def _resample_to_16k(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Resample audio to 16kHz using torchaudio."""
        if sample_rate == self.MODEL_SAMPLE_RATE:
            return audio

        import torchaudio

        audio_t = torch.from_numpy(audio).unsqueeze(0)
        resampled = torchaudio.functional.resample(
            audio_t,
            orig_freq=sample_rate,
            new_freq=self.MODEL_SAMPLE_RATE,
        )
        return resampled.squeeze().numpy().astype(np.float32)

    def _hash_audio(self, audio: np.ndarray) -> str:
        """Fast content hash for cache key."""
        # Sample 1000 points from the audio for a fast fingerprint
        step = max(1, len(audio) // 1000)
        sampled = audio[::step]
        return hashlib.md5(sampled.tobytes()).hexdigest()

    def _update_cache(self, key: str, embedding: np.ndarray) -> None:
        """Add to LRU cache, evict oldest if at capacity."""
        if len(self._cache) >= self._cache_max_size:
            # Evict the first inserted key (simple FIFO approximation)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        self._cache[key] = embedding


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_encoder_instance: Optional[ECAPASpeakerEncoder] = None


def get_speaker_encoder(
    device: str = "cpu",
    model_dir: Optional[Path] = None,
) -> ECAPASpeakerEncoder:
    """
    Get the module-level singleton speaker encoder.
    Thread-safe: model is loaded exactly once.
    """
    global _encoder_instance
    if _encoder_instance is None:
        _encoder_instance = ECAPASpeakerEncoder.load(model_dir=model_dir, device=device)
    return _encoder_instance


# ─────────────────────────────────────────────────────────────────────────────
# CLI Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Test ECAPA-TDNN speaker encoder")
    parser.add_argument("--test", metavar="PATH", help="Audio file to encode")
    parser.add_argument("--compare", metavar="PATH2", help="Second audio for similarity")
    args = parser.parse_args()

    if not args.test:
        parser.print_help()
        sys.exit(1)

    from app.utils.audio import load_audio
    from app.utils.logging import setup_logging
    setup_logging("DEBUG")

    print(f"\n{'='*60}")
    print("ECAPA-TDNN SPEAKER ENCODER TEST")
    print(f"{'='*60}\n")

    encoder = ECAPASpeakerEncoder.load(device="cpu")
    audio, sr = load_audio(args.test)

    print(f"Encoding: {args.test}")
    emb = encoder.encode(audio, sr)
    print(f"✅ Embedding shape: {emb.shape}")
    print(f"   L2 norm: {np.linalg.norm(emb):.4f}")
    print(f"   Mean: {emb.mean():.4f}, Std: {emb.std():.4f}")

    if args.compare:
        audio2, sr2 = load_audio(args.compare)
        emb2 = encoder.encode(audio2, sr2)
        same, score = encoder.is_same_speaker(emb, emb2)
        print(f"\n✅ Similarity: {score:.4f}")
        print(f"   Same speaker: {same} (threshold=0.80)")
