"""
utils/audio.py — Production Audio Processing Utilities
=======================================================
Complete audio I/O, validation, preprocessing, and analysis utilities.
All functions are stateless and independently testable.

Design decisions:
- Always return float32 numpy arrays normalized to [-1.0, 1.0]
- All resampling done with torchaudio (polyphase filter, higher quality than librosa)
- VAD uses WebRTC VAD (C implementation, fast and accurate)
- Noise reduction uses noisereduce (non-destructive, preserves voice quality)

Run standalone test:
    python -m app.utils.audio --test path/to/audio.wav
"""

from __future__ import annotations

import io
import struct
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import librosa
import numpy as np
import noisereduce as nr
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T

from app.utils.logging import get_logger

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED_FORMATS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm"}
SILENCE_THRESHOLD_DB = -50.0          # Below this = silence
VAD_FRAME_DURATION_MS = 30            # WebRTC VAD frame size (10|20|30ms)
VAD_SAMPLE_RATE = 16000               # WebRTC VAD requires 8k/16k/32k/48k Hz


# ─────────────────────────────────────────────────────────────────────────────
# Core I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(
    source: Path | str | bytes | io.BytesIO,
    target_sr: int = 22050,
    mono: bool = True,
    normalize: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio from file path or raw bytes, resample, and return as float32.

    Args:
        source:     File path, bytes object, or BytesIO buffer.
        target_sr:  Desired sample rate. Audio will be resampled if needed.
        mono:       If True, mix down to mono.
        normalize:  If True, peak-normalize to [-1.0, 1.0].

    Returns:
        Tuple of (waveform: float32 ndarray shape [samples], sample_rate: int)

    Raises:
        ValueError: If audio format is unsupported or file is corrupted.
        RuntimeError: If resampling fails.
    """
    log.debug("Loading audio", source=str(source)[:80])

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix.lower() not in SUPPORTED_FORMATS:
                raise ValueError(f"Unsupported format: {path.suffix}. Supported: {SUPPORTED_FORMATS}")
            waveform, sr = torchaudio.load(str(path))
        elif isinstance(source, (bytes, io.BytesIO)):
            buf = io.BytesIO(source) if isinstance(source, bytes) else source
            waveform, sr = torchaudio.load(buf)
        else:
            raise TypeError(f"Unsupported source type: {type(source)}")
    except Exception as exc:
        log.error("Failed to load audio", error=str(exc))
        raise ValueError(f"Could not load audio: {exc}") from exc

    # Mono mix-down (average channels)
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if sr != target_sr:
        resampler = T.Resample(orig_freq=sr, new_freq=target_sr, resampling_method="sinc_interp_hann")
        waveform = resampler(waveform)
        sr = target_sr

    # Convert to numpy float32
    audio = waveform.squeeze().numpy().astype(np.float32)

    # Peak normalize
    if normalize:
        peak = np.abs(audio).max()
        if peak > 1e-8:
            audio = audio / peak

    log.debug(
        "Audio loaded",
        shape=audio.shape,
        sr=sr,
        duration_s=round(len(audio) / sr, 2),
    )
    return audio, sr


def save_audio(
    audio: np.ndarray,
    path: Path | str,
    sample_rate: int = 22050,
    format: str = "WAV",
    subtype: str = "PCM_16",
) -> Path:
    """
    Save float32 audio array to disk.

    Args:
        audio:       Float32 array of shape [samples].
        path:        Output file path.
        sample_rate: Sample rate in Hz.
        format:      soundfile format string (WAV, FLAC, OGG).
        subtype:     Bit depth (PCM_16, PCM_24, FLOAT).

    Returns:
        Path to saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Clip to valid range before saving
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

    sf.write(str(path), audio, sample_rate, format=format, subtype=subtype)
    log.debug("Audio saved", path=str(path), duration_s=round(len(audio) / sample_rate, 2))
    return path


def audio_to_bytes(
    audio: np.ndarray,
    sample_rate: int = 22050,
    format: str = "WAV",
) -> bytes:
    """Serialize audio array to bytes (for API responses / Redis caching)."""
    buf = io.BytesIO()
    audio_clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    sf.write(buf, audio_clipped, sample_rate, format=format, subtype="PCM_16")
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

class AudioValidationError(ValueError):
    """Raised when audio fails quality or format validation."""
    pass


def validate_audio(
    audio: np.ndarray,
    sample_rate: int,
    min_duration_s: float = 2.0,
    max_duration_s: float = 30.0,
    min_snr_db: float = 5.0,
) -> dict:
    """
    Validate audio quality and duration constraints.

    Args:
        audio:          Float32 audio array.
        sample_rate:    Sample rate in Hz.
        min_duration_s: Minimum acceptable duration in seconds.
        max_duration_s: Maximum acceptable duration in seconds.
        min_snr_db:     Minimum estimated SNR in dB.

    Returns:
        Dict with validation results and quality metrics.

    Raises:
        AudioValidationError: If audio fails any constraint.
    """
    duration = len(audio) / sample_rate
    rms_db = amplitude_to_db(np.sqrt(np.mean(audio ** 2) + 1e-10))
    peak_db = amplitude_to_db(np.abs(audio).max() + 1e-10)

    metrics = {
        "duration_s": round(duration, 3),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "sample_rate": sample_rate,
        "num_samples": len(audio),
    }

    if duration < min_duration_s:
        raise AudioValidationError(
            f"Audio too short: {duration:.1f}s. Minimum is {min_duration_s}s. "
            "Please provide a longer recording for better voice cloning quality."
        )

    if duration > max_duration_s:
        raise AudioValidationError(
            f"Audio too long: {duration:.1f}s. Maximum is {max_duration_s}s. "
            "Please trim the recording to the clearest {max_duration_s}s segment."
        )

    if rms_db < SILENCE_THRESHOLD_DB:
        raise AudioValidationError(
            f"Audio appears to be silence (RMS: {rms_db:.1f} dB). "
            "Please check your recording."
        )

    # Estimate SNR via simple noise floor estimation (quiet frames vs speech frames)
    estimated_snr = _estimate_snr(audio, sample_rate)
    metrics["estimated_snr_db"] = round(estimated_snr, 2)

    if estimated_snr < min_snr_db:
        log.warning(
            "Low SNR audio — proceeding but quality may be reduced",
            snr_db=estimated_snr,
        )

    metrics["valid"] = True
    log.info("Audio validation passed", **metrics)
    return metrics


def _estimate_snr(audio: np.ndarray, sample_rate: int) -> float:
    """Estimate SNR by comparing speech frames vs noise floor frames."""
    frame_length = int(0.025 * sample_rate)   # 25ms frames
    hop_length = int(0.010 * sample_rate)      # 10ms hop

    # Compute RMS energy per frame
    frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    rms_per_frame = np.sqrt(np.mean(frames ** 2, axis=0))

    if len(rms_per_frame) == 0:
        return 0.0

    # Noise floor: 10th percentile of RMS (quiet frames)
    noise_floor = np.percentile(rms_per_frame, 10)
    signal_level = np.percentile(rms_per_frame, 90)

    if noise_floor < 1e-10:
        return 60.0  # Effectively infinite SNR (very clean recording)

    snr = 20 * np.log10((signal_level + 1e-10) / (noise_floor + 1e-10))
    return float(np.clip(snr, 0.0, 80.0))


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def reduce_noise(
    audio: np.ndarray,
    sample_rate: int,
    stationary: bool = True,
    prop_decrease: float = 0.75,
) -> np.ndarray:
    """
    Apply spectral noise reduction using noisereduce.

    Args:
        audio:          Float32 audio array.
        sample_rate:    Sample rate in Hz.
        stationary:     If True, assumes stationary noise (faster).
                        If False, uses adaptive non-stationary noise model.
        prop_decrease:  Proportion to reduce noise by [0.0, 1.0].
                        0.75 = reduce noise by 75%, preserving naturalness.

    Returns:
        Denoised float32 audio array.
    """
    log.debug("Applying noise reduction", stationary=stationary, prop_decrease=prop_decrease)
    try:
        denoised = nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            stationary=stationary,
            prop_decrease=prop_decrease,
            n_std_thresh_stationary=1.5,
            chunk_size=60000,
            padding=30000,
        )
        return denoised.astype(np.float32)
    except Exception as exc:
        log.warning("Noise reduction failed — using original audio", error=str(exc))
        return audio


def apply_vad_trim(
    audio: np.ndarray,
    sample_rate: int,
    aggressiveness: int = 2,
    frame_duration_ms: int = 30,
    min_speech_ratio: float = 0.3,
) -> np.ndarray:
    """
    Trim silence using WebRTC VAD — faster and more accurate than librosa.

    Args:
        audio:              Float32 audio array.
        sample_rate:        Sample rate (will resample to 16kHz for VAD).
        aggressiveness:     VAD aggressiveness 0-3 (0=lenient, 3=aggressive).
        frame_duration_ms:  Frame size in ms (10, 20, or 30).
        min_speech_ratio:   If speech ratio < this, skip trimming.

    Returns:
        Trimmed audio array (same sample rate as input).
    """
    try:
        import webrtcvad
    except ImportError:
        log.warning("webrtcvad not installed — falling back to librosa trim")
        trimmed, _ = librosa.effects.trim(audio, top_db=25)
        return trimmed.astype(np.float32)

    log.debug("Applying WebRTC VAD trim", aggressiveness=aggressiveness)

    vad = webrtcvad.Vad(aggressiveness)

    # VAD requires 16kHz (or 8k/32k/48k) PCM16
    vad_sr = VAD_SAMPLE_RATE
    if sample_rate != vad_sr:
        audio_16k = torchaudio.functional.resample(
            torch.from_numpy(audio).unsqueeze(0),
            orig_freq=sample_rate,
            new_freq=vad_sr,
        ).squeeze().numpy()
    else:
        audio_16k = audio.copy()

    # Convert to 16-bit PCM bytes
    audio_int16 = (audio_16k * 32767).clip(-32768, 32767).astype(np.int16)

    frame_samples = int(vad_sr * frame_duration_ms / 1000)
    total_frames = len(audio_int16) // frame_samples

    speech_mask = []
    for i in range(total_frames):
        start = i * frame_samples
        frame_bytes = audio_int16[start : start + frame_samples].tobytes()
        try:
            is_speech = vad.is_speech(frame_bytes, vad_sr)
        except Exception:
            is_speech = True
        speech_mask.append(is_speech)

    speech_ratio = sum(speech_mask) / max(len(speech_mask), 1)

    if speech_ratio < min_speech_ratio:
        log.warning(
            "Low speech ratio — VAD trim skipped",
            speech_ratio=round(speech_ratio, 3),
        )
        return audio

    # Map speech frame mask back to original sample rate
    ratio = sample_rate / vad_sr
    speech_samples_orig = []

    for i, is_speech in enumerate(speech_mask):
        if is_speech:
            orig_start = int(i * frame_samples * ratio)
            orig_end = int((i + 1) * frame_samples * ratio)
            speech_samples_orig.append((orig_start, min(orig_end, len(audio))))

    if not speech_samples_orig:
        return audio

    # Include a small buffer around speech segments
    buffer_samples = int(0.1 * sample_rate)  # 100ms buffer
    first_speech = max(0, speech_samples_orig[0][0] - buffer_samples)
    last_speech = min(len(audio), speech_samples_orig[-1][1] + buffer_samples)

    trimmed = audio[first_speech:last_speech]
    log.debug(
        "VAD trim complete",
        original_s=round(len(audio) / sample_rate, 2),
        trimmed_s=round(len(trimmed) / sample_rate, 2),
        speech_ratio=round(speech_ratio, 3),
    )
    return trimmed.astype(np.float32)


def normalize_loudness(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -23.0,
) -> np.ndarray:
    """
    Normalize audio to target loudness in LUFS (ITU-R BS.1770-4 / EBU R128).
    This is the broadcast standard used by Spotify, YouTube, Netflix.

    Args:
        audio:          Float32 audio array.
        sample_rate:    Sample rate in Hz.
        target_lufs:    Target integrated loudness (typically -23 LUFS for broadcast,
                        -14 LUFS for streaming platforms).

    Returns:
        Loudness-normalized float32 audio array.
    """
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sample_rate)  # BS.1770 meter
        loudness = meter.integrated_loudness(audio)

        if np.isinf(loudness) or np.isnan(loudness):
            log.warning("Could not measure loudness — returning original")
            return audio

        normalized = pyln.normalize.loudness(audio, loudness, target_lufs)
        # Hard limiter at -1dBFS to prevent clipping
        normalized = np.clip(normalized, -0.891, 0.891)
        return normalized.astype(np.float32)

    except ImportError:
        # Fallback: simple RMS normalization
        log.warning("pyloudnorm not available — using RMS normalization")
        rms = np.sqrt(np.mean(audio ** 2) + 1e-10)
        target_rms = 10 ** (target_lufs / 20.0)
        return (audio * (target_rms / rms)).clip(-1.0, 1.0).astype(np.float32)
    except Exception as exc:
        log.warning("Loudness normalization failed", error=str(exc))
        return audio


def preprocess_for_cloning(
    audio: np.ndarray,
    sample_rate: int,
    apply_noise_reduction: bool = True,
    apply_vad: bool = True,
    vad_aggressiveness: int = 2,
    target_sr: int = 22050,
) -> np.ndarray:
    """
    Complete preprocessing pipeline for voice cloning input.
    Applies: resample → noise reduction → VAD trim → loudness normalize.

    Args:
        audio:                  Raw float32 audio.
        sample_rate:            Input sample rate.
        apply_noise_reduction:  Whether to denoise.
        apply_vad:              Whether to trim silence.
        vad_aggressiveness:     VAD sensitivity 0-3.
        target_sr:              Output sample rate.

    Returns:
        Preprocessed float32 audio at target_sr.
    """
    log.info(
        "Starting audio preprocessing pipeline",
        original_duration_s=round(len(audio) / sample_rate, 2),
        apply_noise_reduction=apply_noise_reduction,
        apply_vad=apply_vad,
    )

    # Step 1: Resample
    if sample_rate != target_sr:
        audio_t = torch.from_numpy(audio).unsqueeze(0)
        audio_t = torchaudio.functional.resample(audio_t, sample_rate, target_sr)
        audio = audio_t.squeeze().numpy()
        sample_rate = target_sr

    # Step 2: Noise reduction
    if apply_noise_reduction:
        audio = reduce_noise(audio, sample_rate)

    # Step 3: VAD silence trimming
    if apply_vad:
        audio = apply_vad_trim(audio, sample_rate, aggressiveness=vad_aggressiveness)

    # Step 4: Loudness normalization
    audio = normalize_loudness(audio, sample_rate)

    log.info(
        "Preprocessing complete",
        final_duration_s=round(len(audio) / sample_rate, 2),
        sample_rate=sample_rate,
    )
    return audio


# ─────────────────────────────────────────────────────────────────────────────
# Analysis Utilities
# ─────────────────────────────────────────────────────────────────────────────

def compute_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: Optional[float] = 8000.0,
) -> np.ndarray:
    """
    Compute log mel-spectrogram.

    Returns:
        Log mel-spectrogram of shape [n_mels, time_frames].
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    return log_mel.astype(np.float32)


def compute_f0(
    audio: np.ndarray,
    sample_rate: int,
    fmin: float = 50.0,
    fmax: float = 600.0,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract fundamental frequency (pitch) contour using CREPE-like PYIN.

    Returns:
        Tuple of (f0 contour array, voiced flag array).
        Unvoiced frames have F0 = 0.
    """
    f0, voiced_flag, _ = librosa.pyin(
        y=audio,
        fmin=fmin,
        fmax=fmax,
        sr=sample_rate,
        hop_length=hop_length,
        fill_na=0.0,
    )
    return f0.astype(np.float32), voiced_flag


def get_audio_info(audio: np.ndarray, sample_rate: int) -> dict:
    """Return a comprehensive summary of audio properties."""
    duration = len(audio) / sample_rate
    rms = np.sqrt(np.mean(audio ** 2))
    f0, voiced = compute_f0(audio, sample_rate)
    voiced_f0 = f0[voiced > 0.5]

    return {
        "duration_s": round(duration, 3),
        "sample_rate": sample_rate,
        "num_samples": len(audio),
        "rms_db": round(amplitude_to_db(rms), 2),
        "peak_db": round(amplitude_to_db(np.abs(audio).max()), 2),
        "mean_f0_hz": round(float(np.mean(voiced_f0)), 2) if len(voiced_f0) > 0 else 0.0,
        "voiced_ratio": round(float(np.mean(voiced)), 3),
        "estimated_snr_db": round(_estimate_snr(audio, sample_rate), 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def amplitude_to_db(amplitude: float | np.ndarray, ref: float = 1.0) -> float | np.ndarray:
    """Convert linear amplitude to decibels."""
    return 20.0 * np.log10(np.maximum(np.abs(amplitude), 1e-10) / ref)


def db_to_amplitude(db: float | np.ndarray) -> float | np.ndarray:
    """Convert decibels to linear amplitude."""
    return 10.0 ** (db / 20.0)


def split_audio_segments(
    audio: np.ndarray,
    sample_rate: int,
    segment_duration_s: float = 6.0,
    overlap_s: float = 0.5,
) -> list[np.ndarray]:
    """
    Split long audio into overlapping segments.
    Useful for extracting multiple short reference clips from a long recording.

    Args:
        audio:              Float32 audio array.
        sample_rate:        Sample rate in Hz.
        segment_duration_s: Duration of each segment in seconds.
        overlap_s:          Overlap between consecutive segments in seconds.

    Returns:
        List of audio segment arrays.
    """
    seg_len = int(segment_duration_s * sample_rate)
    hop_len = int((segment_duration_s - overlap_s) * sample_rate)
    segments = []

    for start in range(0, len(audio) - seg_len + 1, hop_len):
        segment = audio[start : start + seg_len]
        segments.append(segment.astype(np.float32))

    # Include tail if long enough
    if len(audio) % hop_len > int(0.5 * sample_rate):  # > 500ms tail
        tail = audio[-(len(audio) % hop_len):]
        if len(tail) >= int(2.0 * sample_rate):
            segments.append(tail.astype(np.float32))

    return segments


# ─────────────────────────────────────────────────────────────────────────────
# CLI Test Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test audio utilities")
    parser.add_argument("--test", metavar="PATH", help="Path to audio file for testing")
    args = parser.parse_args()

    if args.test:
        from app.utils.logging import setup_logging
        setup_logging("DEBUG")

        print(f"\n{'='*60}")
        print("AUDIO UTILITIES TEST")
        print(f"{'='*60}\n")

        audio, sr = load_audio(args.test, target_sr=22050)
        print(f"✅ Loaded: {len(audio)/sr:.2f}s @ {sr}Hz")

        info = get_audio_info(audio, sr)
        for k, v in info.items():
            print(f"   {k}: {v}")

        processed = preprocess_for_cloning(audio, sr)
        print(f"\n✅ Preprocessed: {len(processed)/sr:.2f}s")

        save_audio(processed, "/tmp/test_output.wav", sr)
        print(f"✅ Saved to /tmp/test_output.wav")

        try:
            validate_audio(audio, sr)
            print("✅ Validation passed")
        except AudioValidationError as e:
            print(f"❌ Validation failed: {e}")
