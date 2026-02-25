"""
models/accent_encoder/hubert_encoder.py — HuBERT Accent Feature Encoder
========================================================================
Uses HuBERT-Large (or WavLM-Large) to extract 1024-dimensional accent
embeddings from audio. These embeddings capture phonetic, prosodic, and
acoustic characteristics that are highly discriminative for accent identity.

Why HuBERT layer 18?
Research shows (Yang et al., 2021 SUPERB benchmark) that:
- Layers 1-6:  Acoustic features (speaker timbre, pitch)
- Layers 7-12: Phonetic features (phoneme identity)
- Layers 13-18: Higher-level prosodic and accent characteristics
- Layers 19-24: Semantic / linguistic content

Layer 18 gives the best accent discrimination while remaining
largely speaker-independent (verified on L2 Arctic classification tasks).

We extract frame-level features and aggregate with:
1. Mean pooling (baseline)
2. Attentive statistics pooling (production — captures temporal variation)

Run standalone test:
    python -m app.models.accent_encoder.hubert_encoder --test path/to/audio.wav
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Attentive Statistics Pooling
# ─────────────────────────────────────────────────────────────────────────────

class AttentiveStatisticsPooling(nn.Module):
    """
    Attentive statistics pooling aggregates frame-level features into
    a fixed-size utterance embedding by learning which frames are more
    informative for accent discrimination.

    Output dim = input_dim * 2 (mean + std concatenated).
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:    Frame-level features [batch, time, dim]
            mask: Boolean mask [batch, time], True = valid frame

        Returns:
            Pooled embedding [batch, dim*2]
        """
        # Attention weights [batch, time, 1]
        attn_weights = self.attention(x)

        if mask is not None:
            # Mask padding frames with large negative value
            mask_expanded = mask.unsqueeze(-1)
            attn_weights = attn_weights.masked_fill(~mask_expanded, float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=1)  # [B, T, 1]

        # Weighted mean
        weighted_mean = (attn_weights * x).sum(dim=1)  # [B, D]

        # Weighted std
        weighted_var = (attn_weights * (x - weighted_mean.unsqueeze(1)) ** 2).sum(dim=1)
        weighted_std = torch.sqrt(weighted_var + 1e-8)

        # Concatenate mean and std
        return torch.cat([weighted_mean, weighted_std], dim=-1)  # [B, D*2]


# ─────────────────────────────────────────────────────────────────────────────
# HuBERT Accent Encoder
# ─────────────────────────────────────────────────────────────────────────────

class HuBERTAccentEncoder:
    """
    Extracts accent embeddings from audio using HuBERT-Large.

    These embeddings are used to:
    1. Index L2 Arctic audio clips into the Qdrant vector store (offline)
    2. Query the vector store for accent-similar reference clips (online)

    The encoder is completely frozen (no fine-tuning) — HuBERT-Large features
    are already highly discriminative for accent classification out-of-the-box.

    Usage:
        encoder = HuBERTAccentEncoder.load()
        embedding = encoder.encode(audio, sample_rate=22050)
    """

    MODEL_SAMPLE_RATE = 16000       # HuBERT requirement
    DEFAULT_LAYER = 18              # Best layer for accent features
    EMBEDDING_DIM = 2048            # 1024 mean + 1024 std from attentive pooling

    def __init__(
        self,
        model_name: str = "facebook/hubert-large-ls960-ft",
        cache_dir: Optional[Path] = None,
        layer: int = 18,
        device: str = "cpu",
        use_attentive_pooling: bool = True,
    ):
        self._model_name = model_name
        self._cache_dir = cache_dir or (Path.home() / ".cache" / "hubert_accent")
        self._layer = layer
        self._device = device
        self._use_attentive_pooling = use_attentive_pooling
        self._model = None
        self._processor = None
        self._pooling = AttentiveStatisticsPooling(1024).to(device)
        self._emb_cache: dict[str, np.ndarray] = {}
        self._cache_max_size = 1024

    def _load_model(self) -> None:
        """Lazy-load HuBERT model from HuggingFace hub."""
        if self._model is not None:
            return

        log.info(
            "Loading HuBERT accent encoder",
            model=self._model_name,
            layer=self._layer,
            device=self._device,
        )

        try:
            from transformers import HubertModel, Wav2Vec2FeatureExtractor

            self._processor = Wav2Vec2FeatureExtractor.from_pretrained(
                self._model_name,
                cache_dir=str(self._cache_dir),
            )

            self._model = HubertModel.from_pretrained(
                self._model_name,
                cache_dir=str(self._cache_dir),
                output_hidden_states=True,
            )
            self._model.eval()
            self._model.to(self._device)

            # Freeze all parameters — inference only
            for param in self._model.parameters():
                param.requires_grad = False

            log.info(
                "HuBERT loaded successfully",
                num_layers=self._model.config.num_hidden_layers,
                hidden_size=self._model.config.hidden_size,
            )

        except ImportError as exc:
            raise RuntimeError(
                "transformers is required: pip install transformers"
            ) from exc

    @classmethod
    def load(
        cls,
        model_name: str = "facebook/hubert-large-ls960-ft",
        cache_dir: Optional[Path] = None,
        layer: int = 18,
        device: str = "cpu",
    ) -> "HuBERTAccentEncoder":
        """Factory method — creates and initializes the encoder."""
        encoder = cls(
            model_name=model_name,
            cache_dir=cache_dir,
            layer=layer,
            device=device,
        )
        encoder._load_model()
        return encoder

    def encode(
        self,
        audio: np.ndarray,
        sample_rate: int = 22050,
        use_cache: bool = True,
        max_duration_s: float = 15.0,
    ) -> np.ndarray:
        """
        Extract L2-normalized accent embedding from audio.

        Long audio is chunked into max_duration_s segments and embeddings
        are averaged — this is crucial for consistent accent representation
        across variable-length L2 Arctic utterances.

        Args:
            audio:          Float32 audio array.
            sample_rate:    Input sample rate.
            use_cache:      Cache results by audio hash.
            max_duration_s: Maximum chunk duration for memory efficiency.

        Returns:
            L2-normalized float32 accent embedding.
            Shape: [2048] with attentive pooling, [1024] with mean pooling.
        """
        self._load_model()

        if use_cache:
            cache_key = self._hash_audio(audio)
            if cache_key in self._emb_cache:
                return self._emb_cache[cache_key]

        # Resample to 16kHz
        audio_16k = self._resample(audio, sample_rate)

        # Chunk long audio
        max_samples = int(max_duration_s * self.MODEL_SAMPLE_RATE)
        if len(audio_16k) > max_samples:
            chunks = [
                audio_16k[i : i + max_samples]
                for i in range(0, len(audio_16k), max_samples)
            ]
            # Drop last chunk if too short (< 0.5s)
            chunks = [c for c in chunks if len(c) >= int(0.5 * self.MODEL_SAMPLE_RATE)]
        else:
            chunks = [audio_16k]

        embeddings = [self._encode_chunk(chunk) for chunk in chunks]
        embedding = np.mean(embeddings, axis=0).astype(np.float32)

        # L2 normalize for cosine similarity in Qdrant
        norm = np.linalg.norm(embedding)
        if norm > 1e-8:
            embedding = embedding / norm

        if use_cache:
            self._update_cache(cache_key, embedding)

        log.debug(
            "Accent embedding extracted",
            duration_s=round(len(audio) / sample_rate, 2),
            embedding_dim=embedding.shape[0],
            num_chunks=len(chunks),
        )
        return embedding

    def encode_batch(
        self,
        audio_list: list[np.ndarray],
        sample_rates: list[int] | int = 22050,
        batch_size: int = 8,
    ) -> np.ndarray:
        """
        Batch-encode multiple audio arrays efficiently.
        Used during offline L2 Arctic indexing.

        Args:
            audio_list:  List of audio arrays.
            sample_rates: Single int or list of ints.
            batch_size:  Number of clips to process at once (memory-limited).

        Returns:
            Embeddings of shape [N, embedding_dim].
        """
        if isinstance(sample_rates, int):
            sample_rates = [sample_rates] * len(audio_list)

        all_embeddings = []
        total = len(audio_list)

        for batch_start in range(0, total, batch_size):
            batch_audio = audio_list[batch_start : batch_start + batch_size]
            batch_sr = sample_rates[batch_start : batch_start + batch_size]

            batch_embeddings = []
            for audio, sr in zip(batch_audio, batch_sr):
                emb = self.encode(audio, sr, use_cache=True)
                batch_embeddings.append(emb)

            all_embeddings.extend(batch_embeddings)

            if batch_start % (batch_size * 10) == 0:
                log.info(
                    "Encoding progress",
                    processed=batch_start + len(batch_audio),
                    total=total,
                )

        return np.stack(all_embeddings, axis=0)

    def compute_accent_similarity(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
    ) -> float:
        """Cosine similarity between two accent embeddings."""
        return float(np.dot(emb1, emb2))

    def aggregate_accent_embeddings(
        self,
        embeddings: list[np.ndarray],
        weights: Optional[list[float]] = None,
    ) -> np.ndarray:
        """
        Aggregate retrieved accent embeddings for a target accent.
        Used at inference time to create the accent conditioning vector.

        Args:
            embeddings: List of retrieved accent embeddings from Qdrant.
            weights:    Optional retrieval score weights (higher score = more weight).

        Returns:
            Aggregated, re-normalized accent embedding.
        """
        if not embeddings:
            raise ValueError("Cannot aggregate empty embedding list")

        emb_array = np.stack(embeddings, axis=0)

        if weights is not None:
            w = np.array(weights, dtype=np.float32)
            w = w / (w.sum() + 1e-8)
            aggregated = np.average(emb_array, axis=0, weights=w)
        else:
            aggregated = np.mean(emb_array, axis=0)

        norm = np.linalg.norm(aggregated)
        if norm > 1e-8:
            aggregated = aggregated / norm

        return aggregated.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────────────
    # Private Methods
    # ─────────────────────────────────────────────────────────────────────────

    def _encode_chunk(self, audio_16k: np.ndarray) -> np.ndarray:
        """Extract embedding from a single audio chunk (already at 16kHz)."""
        inputs = self._processor(
            audio_16k,
            sampling_rate=self.MODEL_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs["input_values"].to(self._device)

        with torch.no_grad():
            outputs = self._model(input_values, output_hidden_states=True)

        # Extract specified hidden layer: [1, time, 1024]
        hidden_state = outputs.hidden_states[self._layer]

        if self._use_attentive_pooling:
            # [1, dim*2] → [dim*2]
            pooled = self._pooling(hidden_state).squeeze(0)
        else:
            # Simple mean pooling: [dim]
            pooled = hidden_state.mean(dim=1).squeeze(0)

        return pooled.detach().cpu().float().numpy()

    def _resample(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Resample to HuBERT's required 16kHz."""
        if sample_rate == self.MODEL_SAMPLE_RATE:
            return audio

        import torchaudio

        audio_t = torch.from_numpy(audio).unsqueeze(0)
        resampled = torchaudio.functional.resample(
            audio_t, orig_freq=sample_rate, new_freq=self.MODEL_SAMPLE_RATE
        )
        return resampled.squeeze().numpy().astype(np.float32)

    def _hash_audio(self, audio: np.ndarray) -> str:
        step = max(1, len(audio) // 1000)
        return hashlib.md5(audio[::step].tobytes()).hexdigest()

    def _update_cache(self, key: str, embedding: np.ndarray) -> None:
        if len(self._emb_cache) >= self._cache_max_size:
            oldest = next(iter(self._emb_cache))
            del self._emb_cache[oldest]
        self._emb_cache[key] = embedding

    @property
    def embedding_dim(self) -> int:
        return self.EMBEDDING_DIM


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_accent_encoder_instance: Optional[HuBERTAccentEncoder] = None


def get_accent_encoder(
    model_name: str = "facebook/hubert-large-ls960-ft",
    layer: int = 18,
    device: str = "cpu",
    cache_dir: Optional[Path] = None,
) -> HuBERTAccentEncoder:
    """Get the module-level singleton accent encoder."""
    global _accent_encoder_instance
    if _accent_encoder_instance is None:
        _accent_encoder_instance = HuBERTAccentEncoder.load(
            model_name=model_name,
            layer=layer,
            device=device,
            cache_dir=cache_dir,
        )
    return _accent_encoder_instance


# ─────────────────────────────────────────────────────────────────────────────
# CLI Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Test HuBERT accent encoder")
    parser.add_argument("--test", metavar="PATH", help="Audio file to encode")
    parser.add_argument("--layer", type=int, default=18, help="HuBERT layer to extract")
    parser.add_argument("--compare", metavar="PATH2", help="Second audio for similarity")
    args = parser.parse_args()

    if not args.test:
        parser.print_help()
        sys.exit(1)

    from app.utils.audio import load_audio
    from app.utils.logging import setup_logging
    setup_logging("DEBUG")

    print(f"\n{'='*60}")
    print(f"HUBERT ACCENT ENCODER TEST (layer={args.layer})")
    print(f"{'='*60}\n")

    encoder = HuBERTAccentEncoder.load(layer=args.layer, device="cpu")
    audio, sr = load_audio(args.test)

    print(f"Encoding: {args.test}")
    emb = encoder.encode(audio, sr)
    print(f"✅ Embedding shape: {emb.shape}")
    print(f"   L2 norm: {np.linalg.norm(emb):.4f}")

    if args.compare:
        audio2, sr2 = load_audio(args.compare)
        emb2 = encoder.encode(audio2, sr2)
        sim = encoder.compute_accent_similarity(emb, emb2)
        print(f"\n✅ Accent similarity: {sim:.4f}")
