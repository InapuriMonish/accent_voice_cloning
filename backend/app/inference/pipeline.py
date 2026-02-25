"""
inference/pipeline.py — Core Voice Cloning Inference Pipeline
=============================================================
Orchestrates the complete inference flow:

1. Preprocess user voice (denoise, VAD trim, normalize)
2. Extract speaker embedding via ECAPA-TDNN
3. Retrieve accent reference audio clips from Qdrant RAG store
4. Synthesize with XTTS v2 conditioned on speaker + accent references
5. Post-process output (loudness normalize, format)

Architecture note:
XTTS v2 uses the reference audio clips directly as speaker conditioning
(not the ECAPA-TDNN embeddings). The ECAPA embeddings are used for:
- Speaker similarity validation
- Cache key generation
- Speaker identity logging/analytics
The Qdrant retrieval provides the actual audio files fed to XTTS v2.

Performance on Mac M-series CPU:
- XTTS v2 CPU: ~15-30s for a 10-word sentence (acceptable for async API)
- HuBERT encoding: ~3-8s per clip (offline/cached)
- Qdrant retrieval: <50ms
- Total latency: ~20-35s (fully async via Celery)

Run standalone test:
    python -m app.inference.pipeline \
        --voice path/to/my_voice.wav \
        --accent hindi \
        --text "The quick brown fox jumps over the lazy dog."
"""

from __future__ import annotations

import time
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable

import numpy as np

from app.utils.logging import get_logger
from app.vector_store.client import QdrantAccentStore
from app.vector_store.retriever import AccentRetriever, AccentRetrievalResult

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CloningRequest:
    """
    Encapsulates a single voice cloning request.
    """
    text: str                          # Text to synthesize
    source_audio: np.ndarray           # User's voice (raw, before preprocessing)
    source_sample_rate: int            # Source audio sample rate
    target_accent: str                 # e.g. "hindi", "mandarin", "arabic"
    # Optional blending: if set, blend target_accent with blend_accent at blend_ratio
    blend_accent: Optional[str] = None
    blend_ratio: float = 0.5          # 0.0=target_accent, 1.0=blend_accent
    # Controls how strongly accent is applied (0.0=your voice only, 1.0=max accent).
    # Data from real audio analysis:
    #   0.15 — subtle accent, strongly your voice
    #   0.25 — clear natural accent, clearly sounds like you  ← RECOMMENDED DEFAULT
    #   0.40 — heavy accent, your voice still present but working hard
    #   0.50 — very heavy accent, voice character starts losing to references
    #   0.75+ — accent dominates, voice suppressed
    accent_intensity: float = 0.25
    # Fewer references = stronger user voice presence.
    # 4 retrieves the best 4 Korean clips; get_conditioning_latents averages them.
    # At 6, the averaged embedding is too strong even with low accent_intensity.
    top_k_references: int = 4
    language: str = "en"
    # Internal tracking
    request_id: Optional[str] = None


@dataclass
class CloningResult:
    """
    Complete result from the voice cloning pipeline.
    """
    audio: np.ndarray                  # Synthesized waveform [samples]
    sample_rate: int                   # Output sample rate (24000 for XTTS v2)
    request_id: Optional[str] = None
    # Timing breakdown
    timings: dict = field(default_factory=dict)
    # Metadata
    accent_used: str = ""
    num_references: int = 0
    speaker_similarity: Optional[float] = None
    error: Optional[str] = None

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate

    @property
    def success(self) -> bool:
        return self.error is None


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class VoiceCloningPipeline:
    """
    Production-grade voice cloning pipeline.

    Designed for:
    - Thread safety: models are loaded once, shared across requests
    - Mac compatibility: all models run on CPU (XTTS v2 MPS support is unstable)
    - Graceful degradation: if optimal components fail, falls back to simpler methods
    - Observability: detailed timing and logging on every request

    Usage:
        pipeline = VoiceCloningPipeline.build(store)
        result = pipeline.clone(request)
        save_audio(result.audio, "output.wav", result.sample_rate)
    """

    # XTTS v2 output sample rate (hardcoded by model)
    XTTS_SAMPLE_RATE = 24000

    # Maximum accent reference files passed to get_conditioning_latents.
    # CRITICAL: more files = stronger accent character but more voice suppression.
    # 3 is the sweet spot — enough to get clean accent style without drowning the user.
    # At 6 files, the averaged Korean embedding is so strong it overwhelms
    # speaker_embedding blending even at low accent_intensity.
    MAX_ACCENT_REFERENCES = 3

    def __init__(
        self,
        store: QdrantAccentStore,
        device: str = "cpu",
        tts_model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        tts_model_cache_dir: Optional[Path] = None,
        speaker_encoder_device: str = "cpu",
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ):
        self._store = store
        self._device = device
        self._tts_model_name = tts_model_name
        self._tts_model_cache_dir = tts_model_cache_dir
        self._speaker_encoder_device = speaker_encoder_device
        self._progress_callback = progress_callback

        # Lazy-loaded components
        self._tts = None
        self._speaker_encoder = None
        self._retriever = None

        log.info(
            "VoiceCloningPipeline initialized",
            device=device,
            tts_model=tts_model_name,
        )

    @classmethod
    def build(
        cls,
        store: QdrantAccentStore,
        device: str = "cpu",
    ) -> "VoiceCloningPipeline":
        """
        Factory method — creates pipeline with settings from config.

        Args:
            store:  Connected QdrantAccentStore instance.
            device: Torch device. Use "cpu" for Mac (XTTS v2 MPS unstable).

        Returns:
            Initialized VoiceCloningPipeline (models NOT yet loaded).
        """
        from app.config import settings

        return cls(
            store=store,
            device=device,
            tts_model_name=settings.tts_model_name,
            tts_model_cache_dir=settings.tts_model_cache_dir,
            speaker_encoder_device=settings.encoder_device,
        )

    def warmup(self) -> None:
        """
        Pre-load all models into memory. Call once at server startup.
        Prevents cold-start latency on the first request.

        Loading order matters for Mac memory pressure:
        1. HuBERT (largest, 316MB) → if it OOMs, fail fast before TTS
        2. ECAPA-TDNN (small, ~30MB)
        3. XTTS v2 (~1.8GB) → load last, highest memory cost
        """
        log.info("Warming up pipeline models...")

        t0 = time.time()

        self._notify_progress("Loading accent encoder (HuBERT-Large)...", 0.1)
        self._get_retriever()  # This also loads HuBERT internally via indexer

        self._notify_progress("Loading speaker encoder (ECAPA-TDNN)...", 0.3)
        self._get_speaker_encoder()

        self._notify_progress("Loading TTS model (XTTS v2)...", 0.6)
        self._get_tts()

        elapsed = time.time() - t0
        log.info("Pipeline warmup complete", elapsed_s=round(elapsed, 1))
        self._notify_progress("Pipeline ready", 1.0)

    def clone(self, request: CloningRequest) -> CloningResult:
        """
        Execute the full voice cloning pipeline for a single request.

        Args:
            request: CloningRequest with source audio, text, and target accent.

        Returns:
            CloningResult with synthesized audio or error information.
        """
        timings = {}
        request_id = request.request_id or self._generate_id()
        log.info(
            "Starting clone request",
            request_id=request_id,
            accent=request.target_accent,
            text_len=len(request.text),
        )

        try:
            # ── Step 1: Preprocess source audio ──────────────────────────────
            self._notify_progress("Preprocessing audio...", 0.05)
            t = time.time()
            processed_audio = self._preprocess_audio(
                request.source_audio,
                request.source_sample_rate,
            )
            timings["preprocess_s"] = round(time.time() - t, 3)
            log.debug("Audio preprocessed", **timings)

            # ── Step 2: Extract speaker embedding ─────────────────────────────
            self._notify_progress("Extracting voice identity...", 0.15)
            t = time.time()
            speaker_embedding = self._extract_speaker_embedding(
                processed_audio,
                sample_rate=22050,
            )
            timings["speaker_encode_s"] = round(time.time() - t, 3)

            # ── Step 3: Retrieve accent references ────────────────────────────
            self._notify_progress("Retrieving accent references...", 0.25)
            t = time.time()
            retrieval = self._retrieve_accent(
                request.target_accent,
                blend_accent=request.blend_accent,
                blend_ratio=request.blend_ratio,
                top_k=request.top_k_references,
            )
            timings["retrieval_s"] = round(time.time() - t, 3)
            log.info(
                "Accent references retrieved",
                accent=retrieval.accent,
                n_references=retrieval.count,
            )

            if retrieval.count == 0:
                return CloningResult(
                    audio=np.array([]),
                    sample_rate=self.XTTS_SAMPLE_RATE,
                    request_id=request_id,
                    error=f"No accent references found for '{request.target_accent}'. "
                          "Ensure the L2 Arctic dataset is indexed. "
                          "Run: python -m app.vector_store.indexer",
                    timings=timings,
                )

            # ── Step 4: Save preprocessed user voice to temp file ─────────────
            # XTTS v2 requires WAV file paths, not numpy arrays
            t = time.time()
            user_voice_path = self._save_temp_wav(
                processed_audio,
                sample_rate=22050,
                prefix="user_voice_",
            )
            timings["save_temp_s"] = round(time.time() - t, 3)

            # ── Step 5: Synthesize with XTTS v2 (two-stage conditioning) ────────
            # The key fix for voice suppression:
            #
            # OLD (broken): pass [user_voice + 6 accent refs] to tts_to_file()
            #   → XTTS averages all 7 embeddings equally → user voice = 14% weight
            #   → accent voices dominate → user voice completely suppressed
            #
            # NEW (correct): extract user's gpt_cond_latent from ONLY their audio,
            #   then blend speaker_embedding from user+accent at a controlled ratio.
            #   gpt_cond_latent is the deep vocal DNA that XTTS's GPT backbone uses
            #   — keeping it pure to the user guarantees their timbre is preserved.
            #   accent_intensity only influences the speaker_embedding blend (style layer).
            self._notify_progress("Synthesizing speech...", 0.45)
            t = time.time()

            accent_ref_paths = [
                ref.audio_path
                for ref in retrieval.references
                if Path(ref.audio_path).exists()
            ][: self.MAX_ACCENT_REFERENCES]

            synthesized = self._synthesize_with_voice_preservation(
                text=request.text,
                user_voice_path=user_voice_path,
                accent_ref_paths=accent_ref_paths,
                language=request.language,
                accent_intensity=request.accent_intensity,
            )
            timings["synthesis_s"] = round(time.time() - t, 3)

            # ── Step 6: Post-process output ───────────────────────────────────
            self._notify_progress("Post-processing...", 0.90)
            t = time.time()
            final_audio = self._postprocess_audio(synthesized)
            timings["postprocess_s"] = round(time.time() - t, 3)

            timings["total_s"] = round(sum(timings.values()), 3)

            # ── Step 7: Compute speaker similarity (quality metric) ───────────
            output_embedding = self._extract_speaker_embedding(
                final_audio, sample_rate=self.XTTS_SAMPLE_RATE
            )
            similarity = float(np.dot(speaker_embedding, output_embedding))

            log.info(
                "Clone complete",
                request_id=request_id,
                output_duration_s=round(len(final_audio) / self.XTTS_SAMPLE_RATE, 2),
                speaker_similarity=round(similarity, 4),
                **{k: v for k, v in timings.items()},
            )

            return CloningResult(
                audio=final_audio,
                sample_rate=self.XTTS_SAMPLE_RATE,
                request_id=request_id,
                timings=timings,
                accent_used=retrieval.accent,
                num_references=retrieval.count,
                speaker_similarity=similarity,
            )

        except Exception as exc:
            log.error("Clone failed", request_id=request_id, error=str(exc), exc_info=True)
            return CloningResult(
                audio=np.array([]),
                sample_rate=self.XTTS_SAMPLE_RATE,
                request_id=request_id,
                error=str(exc),
                timings=timings,
            )

        finally:
            # Cleanup temp files
            try:
                if "user_voice_path" in dir():
                    Path(user_voice_path).unlink(missing_ok=True)
            except Exception:
                pass

    def analyze_accent(self, audio: np.ndarray, sample_rate: int) -> dict:
        """
        Analyze the accent of an uploaded audio clip.
        Returns probability distribution over all indexed accents.

        Uses: encode audio with HuBERT → kNN search in Qdrant →
        aggregate accent labels by inverse distance.

        Args:
            audio:        Float32 audio array.
            sample_rate:  Input sample rate.

        Returns:
            Dict mapping accent → probability (sums to 1.0).
        """
        from app.models.accent_encoder.hubert_encoder import get_accent_encoder
        from app.config import settings

        preprocessed = self._preprocess_audio(audio, sample_rate)
        encoder = get_accent_encoder()
        query_emb = encoder.encode(preprocessed, 22050)

        retrieval = self._get_retriever().retrieve_similar(
            query_embedding=query_emb,
            top_k=20,
            score_threshold=0.4,
        )

        # Aggregate scores by accent
        accent_scores: dict[str, float] = {}
        for ref in retrieval.references:
            accent_scores[ref.accent] = accent_scores.get(ref.accent, 0.0) + ref.score

        # Normalize to probabilities
        total = sum(accent_scores.values())
        if total > 0:
            accent_probs = {a: round(s / total, 4) for a, s in accent_scores.items()}
        else:
            accent_probs = {}

        # Sort by probability
        accent_probs = dict(sorted(accent_probs.items(), key=lambda x: x[1], reverse=True))

        detected = max(accent_probs, key=accent_probs.get) if accent_probs else "unknown"

        log.info("Accent analysis complete", detected=detected, top_prob=accent_probs.get(detected, 0))
        return {
            "detected_accent": detected,
            "confidence": accent_probs.get(detected, 0.0),
            "distribution": accent_probs,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Private: Component Accessors (Lazy Loading)
    # ─────────────────────────────────────────────────────────────────────────

    def _get_tts(self):
        """Lazy-load XTTS v2."""
        if self._tts is not None:
            return self._tts

        log.info("Loading XTTS v2", model=self._tts_model_name, device=self._device)
        t = time.time()

        try:
            from TTS.api import TTS

            self._tts = TTS(
                model_name=self._tts_model_name,
                progress_bar=False,
            ).to(self._device)

            log.info("XTTS v2 loaded", elapsed_s=round(time.time() - t, 1))
        except ImportError as exc:
            raise RuntimeError("Coqui TTS not installed: pip install TTS") from exc
        except Exception as exc:
            log.error("Failed to load XTTS v2", error=str(exc))
            raise

        return self._tts

    def _get_speaker_encoder(self):
        """Lazy-load ECAPA-TDNN speaker encoder."""
        if self._speaker_encoder is not None:
            return self._speaker_encoder

        from app.models.speaker_encoder.ecapa import ECAPASpeakerEncoder

        self._speaker_encoder = ECAPASpeakerEncoder.load(device=self._speaker_encoder_device)
        return self._speaker_encoder

    def _get_retriever(self) -> AccentRetriever:
        """Lazy-load the Qdrant accent retriever."""
        if self._retriever is not None:
            return self._retriever

        self._retriever = AccentRetriever(
            store=self._store,
            default_top_k=6,
            min_duration_s=3.0,
            split_filter="train",
            enable_quality_rerank=True,
        )
        return self._retriever

    # ─────────────────────────────────────────────────────────────────────────
    # Private: Pipeline Steps
    # ─────────────────────────────────────────────────────────────────────────

    def _preprocess_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        """Full preprocessing: denoise → VAD trim → normalize → resample."""
        from app.utils.audio import preprocess_for_cloning
        return preprocess_for_cloning(
            audio=audio,
            sample_rate=sample_rate,
            apply_noise_reduction=True,
            apply_vad=True,
            vad_aggressiveness=2,
            target_sr=22050,
        )

    def _extract_speaker_embedding(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        """Extract 192-dim L2-normalized speaker embedding via ECAPA-TDNN."""
        encoder = self._get_speaker_encoder()
        return encoder.encode(audio, sample_rate, use_cache=True)

    def _retrieve_accent(
        self,
        target_accent: str,
        blend_accent: Optional[str] = None,
        blend_ratio: float = 0.5,
        top_k: int = 6,
    ) -> AccentRetrievalResult:
        """Retrieve accent references — supports single accent or blend."""
        retriever = self._get_retriever()

        if blend_accent and blend_accent != target_accent:
            return retriever.retrieve_blend(
                accent_a=target_accent,
                accent_b=blend_accent,
                blend_ratio=blend_ratio,
                top_k=top_k,
            )
        else:
            return retriever.retrieve_by_accent(
                accent=target_accent,
                top_k=top_k,
                diversify=True,
                use_cache=True,
            )

    def _synthesize_with_voice_preservation(
        self,
        text: str,
        user_voice_path: str,
        accent_ref_paths: list[str],
        language: str = "en",
        accent_intensity: float = 0.5,
    ) -> np.ndarray:
        """
        Two-stage XTTS v2 synthesis that preserves the user's voice.

        WHY THE OLD APPROACH SUPPRESSED THE USER'S VOICE:
        The old code called tts_to_file(speaker_wav=[user_voice, ref1, ref2, ..., ref6]).
        XTTS v2 extracts a speaker embedding from each file and averages them all equally.
        With 1 user file and 6 accent files, the user's voice got only 1/7 = 14% weight.
        The L2 Arctic speakers dominated at 86% — the user's voice was mathematically
        guaranteed to be suppressed.

        HOW THIS FIX WORKS:
        XTTS v2 has two internal conditioning signals:
          1. gpt_cond_latent  — the deep vocal fingerprint used by the GPT backbone.
                                Captures timbre, resonance, voice texture.
                                THIS is what makes output sound like YOU.
          2. speaker_embedding — a compact 512-dim style vector.
                                Controls prosodic patterns and speaking style.
                                THIS is what we can inject accent into.

        We extract gpt_cond_latent from ONLY the user's voice — it stays 100% user.
        We then blend the speaker_embedding between user and accent references
        at the accent_intensity ratio. Even at full intensity, the user's vocal
        DNA (gpt_cond_latent) remains untouched, so their voice is always preserved.

        accent_intensity=0.0 → pure user voice (no accent)
        accent_intensity=0.5 → clear accent, user voice well preserved (recommended)
        accent_intensity=1.0 → maximum accent transfer, user voice still recognisable

        Args:
            text:              Text to synthesize.
            user_voice_path:   Path to preprocessed user voice WAV.
            accent_ref_paths:  Paths to L2 Arctic accent reference WAVs from Qdrant.
            language:          Language code (default "en").
            accent_intensity:  Float 0.0–1.0 controlling accent vs voice weight.

        Returns:
            Synthesized float32 numpy array at 24000 Hz.
        """
        import torch

        tts = self._get_tts()

        # Access the underlying XTTS v2 model directly
        # tts.synthesizer.tts_model is the XttsModel instance
        model = tts.synthesizer.tts_model
        model_config = model.config

        log.debug(
            "Two-stage synthesis started",
            accent_intensity=accent_intensity,
            n_accent_refs=len(accent_ref_paths),
        )

        # ── Stage 1: Extract user's vocal DNA (gpt_cond_latent) ──────────────
        # This is extracted from ONLY the user's voice file.
        # It captures their unique timbre and will not be mixed with accent refs.
        # gpt_cond_latent is what XTTS v2's GPT backbone conditions on at every
        # generation step — keeping it pure to the user is what preserves their voice.
        user_gpt_cond_latent, user_speaker_embedding = model.get_conditioning_latents(
            audio_path=[user_voice_path],
            gpt_cond_len=model_config.gpt_cond_len,
            gpt_cond_chunk_len=model_config.gpt_cond_chunk_len,
            max_ref_length=model_config.max_ref_len,
        )
        log.debug("User conditioning latents extracted")

        # ── Stage 2: Extract accent style embedding ───────────────────────────
        # We extract the speaker_embedding from the L2 Arctic accent references.
        # This captures the accent's prosodic patterns and speaking style.
        # We only blend this into the style layer, NOT the vocal DNA layer.
        if accent_ref_paths and accent_intensity > 0.0:
            _, accent_speaker_embedding = model.get_conditioning_latents(
                audio_path=accent_ref_paths,
                gpt_cond_len=model_config.gpt_cond_len,
                gpt_cond_chunk_len=model_config.gpt_cond_chunk_len,
                max_ref_length=model_config.max_ref_len,
            )
            log.debug("Accent reference conditioning extracted", n_refs=len(accent_ref_paths))

            # ── Stage 3: Orthogonal projection blend ─────────────────────────
            #
            # WHY PLAIN LINEAR BLEND FAILS (the bug your audio exposed):
            # Linear blend:  blended = (1-a)×user + a×accent
            # Problem: the accent embedding contains both accent-SPECIFIC dimensions
            # AND voice-character dimensions (timbre, resonance). Even at a=0.25,
            # the accent's voice-character dimensions pull the output away from you.
            #
            # THE FIX — Orthogonal Accent Injection:
            # Step A: Decompose accent_emb into two parts relative to user_emb:
            #   - accent_parallel: the component IN THE SAME DIRECTION as user_emb
            #                      (this is voice character — we discard it)
            #   - accent_perp:     the component PERPENDICULAR to user_emb
            #                      (this is pure accent style — we keep ONLY this)
            # Step B: Add only the perpendicular (pure accent) component to user_emb.
            #         This injects accent style WITHOUT replacing voice character.
            #
            # Result: user_emb stays dominant; only the accent-UNIQUE dimensions are added.
            # Your voice character is preserved far more strongly than linear blend.

            # Normalize both to unit vectors on the embedding sphere
            user_emb_n = user_speaker_embedding / (
                user_speaker_embedding.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            )
            accent_emb_n = accent_speaker_embedding / (
                accent_speaker_embedding.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            )

            # Project accent onto user direction — this is the "voice character" part
            dot = (accent_emb_n * user_emb_n).sum(dim=-1, keepdim=True)
            accent_parallel = dot * user_emb_n

            # Perpendicular = what's LEFT after removing voice-character overlap
            # This is ONLY the accent-specific style direction
            accent_perp = accent_emb_n - accent_parallel

            # Scale the perpendicular component by accent_intensity
            # Then add to the user embedding — user voice character stays intact
            blended_speaker_embedding = user_emb_n + accent_intensity * accent_perp

            # Re-normalise to unit vector for XTTS v2
            norm = blended_speaker_embedding.norm(dim=-1, keepdim=True)
            blended_speaker_embedding = blended_speaker_embedding / norm.clamp(min=1e-8)

            log.debug(
                "Orthogonal accent blend applied",
                accent_intensity=round(accent_intensity, 3),
                accent_perp_magnitude=round(float(accent_perp.norm()), 4),
                dot_product=round(float(dot.mean()), 4),
            )
        else:
            # No accent refs or intensity=0 → use user's embedding directly
            blended_speaker_embedding = user_speaker_embedding / (
                user_speaker_embedding.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            )
            log.debug("No accent blending — using user voice embedding only")

        # ── Stage 4: Synthesize using user's gpt_cond_latent + blended embedding
        # gpt_cond_latent = 100% user → timbre/resonance FULLY preserved
        # blended_speaker_embedding = user_emb + accent_intensity × accent_perp_only
        out = model.inference(
            text=text,
            language=language,
            gpt_cond_latent=user_gpt_cond_latent,
            speaker_embedding=blended_speaker_embedding,
            temperature=0.75,       # Slightly higher = more natural-sounding output
            length_penalty=1.0,
            repetition_penalty=10.0,
            top_k=50,
            top_p=0.85,
        )

        waveform = out.get("wav", out) if isinstance(out, dict) else out
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.cpu().numpy()

        return np.array(waveform, dtype=np.float32)

    def _postprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        """Loudness normalize and clip to safe range."""
        from app.utils.audio import normalize_loudness
        normalized = normalize_loudness(audio, self.XTTS_SAMPLE_RATE, target_lufs=-20.0)
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def _save_temp_wav(
        self, audio: np.ndarray, sample_rate: int, prefix: str = "tmp_"
    ) -> str:
        """Save audio to a temp file and return the path."""
        from app.utils.audio import save_audio

        tmp = tempfile.NamedTemporaryFile(
            suffix=".wav", prefix=prefix, delete=False
        )
        tmp.close()
        save_audio(audio, Path(tmp.name), sample_rate)
        return tmp.name

    def _notify_progress(self, message: str, progress: float) -> None:
        """Emit progress update via callback (used by Celery tasks for WebSocket updates)."""
        if self._progress_callback:
            try:
                self._progress_callback(message, progress)
            except Exception:
                pass
        log.debug("Pipeline progress", message=message, progress=progress)

    @staticmethod
    def _generate_id() -> str:
        import uuid
        return str(uuid.uuid4())


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton (shared across FastAPI workers)
# ─────────────────────────────────────────────────────────────────────────────

_pipeline_instance: Optional[VoiceCloningPipeline] = None


def get_pipeline() -> VoiceCloningPipeline:
    """Get the module-level pipeline singleton."""
    global _pipeline_instance
    if _pipeline_instance is None:
        raise RuntimeError(
            "Pipeline not initialized. Call initialize_pipeline() at startup."
        )
    return _pipeline_instance


def initialize_pipeline(store: QdrantAccentStore, warmup: bool = True) -> VoiceCloningPipeline:
    """
    Initialize the global pipeline singleton.
    Call this once during FastAPI app lifespan startup.

    Args:
        store:   Connected QdrantAccentStore.
        warmup:  If True, pre-load all models into memory.
    """
    global _pipeline_instance
    _pipeline_instance = VoiceCloningPipeline.build(store=store)

    if warmup:
        _pipeline_instance.warmup()

    return _pipeline_instance


# ─────────────────────────────────────────────────────────────────────────────
# CLI Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from app.config import settings
    from app.utils.audio import load_audio, save_audio
    from app.utils.logging import setup_logging
    from app.vector_store.client import QdrantAccentStore

    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Test the voice cloning pipeline end-to-end")
    parser.add_argument("--voice", required=True, help="Path to source voice WAV file")
    parser.add_argument("--accent", required=True, help="Target accent (e.g. hindi, arabic, mandarin)")
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", default="output_clone.wav", help="Output WAV path")
    parser.add_argument("--blend", help="Second accent to blend with")
    parser.add_argument("--ratio", type=float, default=0.5, help="Blend ratio (0=first, 1=second)")
    parser.add_argument("--analyze", action="store_true", help="Analyze accent of input voice")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("VOICE CLONING PIPELINE — END-TO-END TEST")
    print(f"{'='*60}\n")

    # Connect to Qdrant
    store = QdrantAccentStore.connect(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection_name=settings.qdrant_collection_name,
    )

    pipeline = VoiceCloningPipeline.build(store=store)

    # Load source voice
    print(f"Loading source voice: {args.voice}")
    source_audio, source_sr = load_audio(args.voice)
    print(f"  ✅ Loaded: {len(source_audio)/source_sr:.1f}s @ {source_sr}Hz")

    if args.analyze:
        print("\nAnalyzing accent...")
        analysis = pipeline.analyze_accent(source_audio, source_sr)
        print(f"  Detected: {analysis['detected_accent']} ({analysis['confidence']*100:.1f}% confidence)")
        print("  Distribution:")
        for accent, prob in list(analysis["distribution"].items())[:5]:
            print(f"    {accent}: {prob*100:.1f}%")

    print(f"\nCloning with accent: {args.accent}")
    if args.blend:
        print(f"  Blending with: {args.blend} (ratio={args.ratio})")
    print(f"  Text: {args.text}")
    print()

    request = CloningRequest(
        text=args.text,
        source_audio=source_audio,
        source_sample_rate=source_sr,
        target_accent=args.accent,
        blend_accent=args.blend,
        blend_ratio=args.ratio,
    )

    t0 = time.time()
    result = pipeline.clone(request)
    total = time.time() - t0

    if result.success:
        output_path = Path(args.output)
        save_audio(result.audio, output_path, result.sample_rate)
        print(f"✅ Synthesis complete!")
        print(f"   Output: {output_path} ({result.duration_s:.1f}s)")
        print(f"   Accent used: {result.accent_used}")
        print(f"   References: {result.num_references}")
        print(f"   Speaker similarity: {result.speaker_similarity:.3f}")
        print(f"\n   Timing breakdown:")
        for step, t in result.timings.items():
            print(f"     {step}: {t}s")
        print(f"   Total wall time: {total:.1f}s")
    else:
        print(f"❌ Pipeline failed: {result.error}")
        print("\nCommon fixes:")
        print("  1. Start Qdrant: docker run -p 6333:6333 qdrant/qdrant")
        print("  2. Index dataset: python -m app.vector_store.indexer")
        print("  3. Check accent name matches indexed accents")
