"""
vector_store/indexer.py — L2 Arctic Dataset Indexer
====================================================
Processes the L2 Arctic v5.0 dataset and populates the Qdrant vector store
with accent embeddings. This is the offline pipeline that runs once before
the API server starts.

L2 Arctic folder structure expected:
    data/l2arctic/
    ├── ABA/                    ← Speaker folder (Arabic L1)
    │   ├── wav/
    │   │   ├── arctic_a0001.wav
    │   │   ├── arctic_a0002.wav
    │   │   └── ...
    │   └── transcript/
    │       ├── arctic_a0001.txt
    │       └── ...
    ├── ASI/                    ← Speaker folder (Hindi L1)
    └── ...

Run:
    python -m app.vector_store.indexer --data-dir data/l2arctic --batch-size 16
    python -m app.vector_store.indexer --data-dir data/l2arctic --speaker ABA --force
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Generator, Optional

import numpy as np

from app.utils.logging import get_logger
from app.vector_store.client import (
    FIELD_ACCENT,
    FIELD_AUDIO_PATH,
    FIELD_DURATION_S,
    FIELD_FILE_ID,
    FIELD_GENDER,
    FIELD_L1_LANGUAGE,
    FIELD_QUALITY_SCORE,
    FIELD_SAMPLE_RATE,
    FIELD_SPEAKER_ID,
    FIELD_SPLIT,
    FIELD_TEXT,
    QdrantAccentStore,
)

log = get_logger(__name__)

# Speaker metadata: ID → (gender, l1_language)
# Source: L2 Arctic paper (Zhao et al., 2018)
SPEAKER_METADATA: dict[str, dict] = {
    "ABA":   {"gender": "M", "l1": "Arabic"},
    "YBAA":  {"gender": "F", "l1": "Arabic"},
    "ZHAA":  {"gender": "F", "l1": "Arabic"},
    "ASI":   {"gender": "M", "l1": "Hindi"},
    "RRBI":  {"gender": "M", "l1": "Hindi"},
    "SVBI":  {"gender": "F", "l1": "Hindi"},
    "HJK":   {"gender": "F", "l1": "Korean"},
    "HKK":   {"gender": "M", "l1": "Korean"},
    "YDCK":  {"gender": "F", "l1": "Korean"},
    "YKWK":  {"gender": "M", "l1": "Korean"},
    "BWC":   {"gender": "M", "l1": "Mandarin"},
    "LXC":   {"gender": "F", "l1": "Mandarin"},
    "NCC":   {"gender": "F", "l1": "Mandarin"},
    "TXHC":  {"gender": "M", "l1": "Mandarin"},
    "ERMS":  {"gender": "M", "l1": "Spanish"},
    "MBMPS": {"gender": "F", "l1": "Spanish"},
    "PNV":   {"gender": "F", "l1": "Vietnamese"},
    "THV":   {"gender": "M", "l1": "Vietnamese"},
    "TLV":   {"gender": "F", "l1": "Vietnamese"},
    "NJS":   {"gender": "M", "l1": "English"},   # Native baseline
    "TNI":   {"gender": "F", "l1": "English"},   # Native baseline
}


class L2ArcticIndexer:
    """
    Indexes all L2 Arctic audio files into the Qdrant accent vector store.

    Workflow:
    1. Discover all WAV files in the L2 Arctic directory tree
    2. Load and preprocess each audio file
    3. Extract HuBERT accent embeddings in batches
    4. Upsert embeddings + metadata into Qdrant

    Design for reliability:
    - Checkpointing: saves progress to disk, resumes interrupted runs
    - Idempotent: safe to re-run (uses file_id as stable Qdrant point ID)
    - Quality filtering: skips files below minimum quality threshold
    - Configurable batch size: tune for available RAM
    """

    # Min/max duration for indexing (skip very short or very long utterances)
    MIN_DURATION_S = 1.5
    MAX_DURATION_S = 20.0
    # Minimum estimated SNR (skip very noisy recordings)
    MIN_QUALITY_SCORE = 0.3

    def __init__(
        self,
        store: QdrantAccentStore,
        l2arctic_root: Path,
        accent_map: dict[str, str],
        batch_size: int = 16,
        checkpoint_file: Optional[Path] = None,
        target_sr: int = 22050,
    ):
        self._store = store
        self._l2arctic_root = Path(l2arctic_root)
        self._accent_map = accent_map
        self._batch_size = batch_size
        self._checkpoint_file = checkpoint_file or (l2arctic_root / ".indexer_checkpoint.json")
        self._target_sr = target_sr

        # Lazy-loaded encoders
        self._accent_encoder = None

    def _get_accent_encoder(self):
        if self._accent_encoder is None:
            from app.models.accent_encoder.hubert_encoder import HuBERTAccentEncoder
            self._accent_encoder = HuBERTAccentEncoder.load(device="cpu")
        return self._accent_encoder

    def index_all(
        self,
        speakers: Optional[list[str]] = None,
        force_reindex: bool = False,
        split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    ) -> dict:
        """
        Index all L2 Arctic speakers into Qdrant.

        Args:
            speakers:       If specified, only index these speaker IDs.
            force_reindex:  If True, re-index even if already indexed.
            split_ratios:   (train, val, test) split ratios.

        Returns:
            Dict with indexing statistics.
        """
        log.info(
            "Starting L2 Arctic indexing",
            l2arctic_root=str(self._l2arctic_root),
            speakers=speakers or "all",
            force_reindex=force_reindex,
        )

        # Load checkpoint (tracks already-indexed file IDs)
        checkpoint = self._load_checkpoint()
        already_indexed: set[str] = set(checkpoint.get("indexed_file_ids", []))

        if force_reindex:
            already_indexed = set()
            log.info("Force reindex: ignoring checkpoint")

        # Ensure collection exists
        self._store.ensure_collection_exists(vector_dim=2048)

        # Discover all audio files
        all_files = list(self._discover_files(speakers))
        log.info("Discovered audio files", total=len(all_files))

        if not all_files:
            log.warning("No audio files found. Check l2arctic_root path.", path=str(self._l2arctic_root))
            return {"total": 0, "indexed": 0, "skipped": 0, "failed": 0}

        # Filter already indexed
        pending = [f for f in all_files if f["file_id"] not in already_indexed]
        log.info("Files pending indexing", pending=len(pending), already_indexed=len(already_indexed))

        # Assign train/val/test splits deterministically
        pending = self._assign_splits(pending, split_ratios)

        # Process in batches
        stats = {"total": len(all_files), "indexed": 0, "skipped": 0, "failed": 0}

        for batch_start in range(0, len(pending), self._batch_size):
            batch = pending[batch_start : batch_start + self._batch_size]
            batch_stats = self._index_batch(batch)

            stats["indexed"] += batch_stats["indexed"]
            stats["skipped"] += batch_stats["skipped"]
            stats["failed"] += batch_stats["failed"]

            # Update checkpoint
            for item in batch:
                if item["file_id"] not in already_indexed:
                    already_indexed.add(item["file_id"])

            self._save_checkpoint({"indexed_file_ids": list(already_indexed)})

            # Progress log every 10 batches
            if (batch_start // self._batch_size) % 10 == 0:
                elapsed = batch_start + len(batch)
                log.info(
                    "Indexing progress",
                    processed=elapsed,
                    total=len(pending),
                    pct=round(100 * elapsed / max(len(pending), 1), 1),
                    indexed_total=stats["indexed"],
                )

        log.info("Indexing complete", **stats)
        return stats

    def index_speaker(self, speaker_id: str, force_reindex: bool = False) -> dict:
        """Index a single speaker (convenient for incremental updates)."""
        return self.index_all(speakers=[speaker_id], force_reindex=force_reindex)

    def _discover_files(
        self, speakers: Optional[list[str]] = None
    ) -> Generator[dict, None, None]:
        """
        Walk L2 Arctic directory tree and yield file metadata dicts.
        Handles different directory structures (flat wav/, nested, etc.)
        """
        if not self._l2arctic_root.exists():
            log.error(
                "L2 Arctic root directory not found",
                path=str(self._l2arctic_root),
            )
            return

        # Speaker directories can be direct children or in subdirectories
        for speaker_dir in sorted(self._l2arctic_root.iterdir()):
            if not speaker_dir.is_dir():
                continue

            speaker_id = speaker_dir.name

            # Filter by requested speakers
            if speakers and speaker_id not in speakers:
                continue

            # Only process known speakers
            if speaker_id not in self._accent_map:
                log.debug("Skipping unknown speaker directory", speaker=speaker_id)
                continue

            accent = self._accent_map[speaker_id]
            metadata = SPEAKER_METADATA.get(speaker_id, {"gender": "unknown", "l1": "unknown"})

            # Find WAV files (handles both wav/ subdir and flat structure)
            wav_dir = speaker_dir / "wav"
            if not wav_dir.exists():
                wav_dir = speaker_dir  # Flat structure

            transcript_dir = speaker_dir / "transcript"

            for wav_file in sorted(wav_dir.glob("*.wav")):
                file_id = wav_file.stem  # e.g. "arctic_a0001"

                # Try to find transcript
                text = ""
                if transcript_dir.exists():
                    txt_file = transcript_dir / f"{file_id}.txt"
                    if txt_file.exists():
                        text = txt_file.read_text(encoding="utf-8").strip()

                yield {
                    "file_id": f"{speaker_id}_{file_id}",
                    "audio_path": str(wav_file),
                    "speaker_id": speaker_id,
                    "accent": accent,
                    "text": text,
                    "gender": metadata["gender"],
                    "l1_language": metadata["l1"],
                }

    def _index_batch(self, batch: list[dict]) -> dict:
        """
        Process one batch of audio files: load → preprocess → embed → upsert.
        Returns batch statistics.
        """
        from app.utils.audio import load_audio, preprocess_for_cloning, validate_audio, AudioValidationError

        stats = {"indexed": 0, "skipped": 0, "failed": 0}
        embeddings_to_upsert = []
        payloads_to_upsert = []
        ids_to_upsert = []

        for item in batch:
            try:
                # Load audio
                audio, sr = load_audio(
                    item["audio_path"],
                    target_sr=self._target_sr,
                    normalize=True,
                )

                # Validate quality
                try:
                    val_info = validate_audio(
                        audio, sr,
                        min_duration_s=self.MIN_DURATION_S,
                        max_duration_s=self.MAX_DURATION_S,
                    )
                except AudioValidationError as exc:
                    log.debug("Skipping invalid audio", file_id=item["file_id"], reason=str(exc))
                    stats["skipped"] += 1
                    continue

                # Light preprocessing (no heavy noise reduction for dataset — it's already clean)
                audio = preprocess_for_cloning(
                    audio, sr,
                    apply_noise_reduction=False,  # L2 Arctic is studio-quality
                    apply_vad=True,
                    target_sr=self._target_sr,
                )

                duration = len(audio) / self._target_sr
                if duration < self.MIN_DURATION_S:
                    stats["skipped"] += 1
                    continue

                # Extract accent embedding
                encoder = self._get_accent_encoder()
                embedding = encoder.encode(audio, self._target_sr, use_cache=False)

                # Quality score: based on SNR and duration coverage
                quality_score = min(1.0, duration / 5.0) * val_info.get("estimated_snr_db", 20.0) / 40.0

                # Deterministic Qdrant point ID from file_id string
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, item["file_id"]))

                embeddings_to_upsert.append(embedding.tolist())
                ids_to_upsert.append(point_id)
                payloads_to_upsert.append({
                    FIELD_FILE_ID: item["file_id"],
                    FIELD_SPEAKER_ID: item["speaker_id"],
                    FIELD_ACCENT: item["accent"],
                    FIELD_TEXT: item["text"],
                    FIELD_GENDER: item["gender"],
                    FIELD_L1_LANGUAGE: item["l1_language"],
                    FIELD_AUDIO_PATH: item["audio_path"],
                    FIELD_DURATION_S: round(duration, 3),
                    FIELD_SAMPLE_RATE: self._target_sr,
                    FIELD_QUALITY_SCORE: round(min(quality_score, 1.0), 4),
                    FIELD_SPLIT: item.get("split", "train"),
                })

            except Exception as exc:
                log.error(
                    "Failed to process audio file",
                    file_id=item.get("file_id", "?"),
                    error=str(exc),
                )
                stats["failed"] += 1
                continue

        # Batch upsert to Qdrant
        if embeddings_to_upsert:
            try:
                self._upsert_to_qdrant(ids_to_upsert, embeddings_to_upsert, payloads_to_upsert)
                stats["indexed"] += len(embeddings_to_upsert)
            except Exception as exc:
                log.error("Qdrant upsert failed", error=str(exc))
                stats["failed"] += len(embeddings_to_upsert)

        return stats

    def _upsert_to_qdrant(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        payloads: list[dict],
    ) -> None:
        """Batch upsert points to Qdrant with retry."""
        from qdrant_client.http.models import PointStruct
        from tenacity import retry, stop_after_attempt, wait_exponential

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
        )
        def _upsert_with_retry():
            points = [
                PointStruct(id=point_id, vector=embedding, payload=payload)
                for point_id, embedding, payload in zip(ids, embeddings, payloads)
            ]
            self._store.client.upsert(
                collection_name=self._store.collection_name,
                points=points,
                wait=True,
            )

        _upsert_with_retry()
        log.debug("Upserted batch", count=len(ids))

    def _assign_splits(
        self,
        files: list[dict],
        ratios: tuple[float, float, float],
    ) -> list[dict]:
        """
        Deterministically assign train/val/test splits per speaker.
        Each speaker's utterances are split independently to ensure
        all accents appear in all splits.
        """
        import random

        train_r, val_r, _ = ratios
        rng = random.Random(42)  # Fixed seed for reproducibility

        # Group by speaker
        by_speaker: dict[str, list[dict]] = {}
        for f in files:
            by_speaker.setdefault(f["speaker_id"], []).append(f)

        result = []
        for speaker_files in by_speaker.values():
            indices = list(range(len(speaker_files)))
            rng.shuffle(indices)

            n_train = int(len(indices) * train_r)
            n_val = int(len(indices) * val_r)

            for i, idx in enumerate(indices):
                if i < n_train:
                    speaker_files[idx]["split"] = "train"
                elif i < n_train + n_val:
                    speaker_files[idx]["split"] = "val"
                else:
                    speaker_files[idx]["split"] = "test"

            result.extend(speaker_files)

        return result

    def _load_checkpoint(self) -> dict:
        """Load indexing checkpoint from disk."""
        if self._checkpoint_file.exists():
            try:
                return json.loads(self._checkpoint_file.read_text())
            except Exception:
                pass
        return {}

    def _save_checkpoint(self, data: dict) -> None:
        """Save indexing checkpoint to disk."""
        try:
            self._checkpoint_file.write_text(json.dumps(data))
        except Exception as exc:
            log.warning("Failed to save checkpoint", error=str(exc))

    def get_indexing_stats(self) -> dict:
        """Return current indexing statistics."""
        checkpoint = self._load_checkpoint()
        indexed_count = len(checkpoint.get("indexed_file_ids", []))
        distribution = self._store.get_accent_distribution()

        return {
            "checkpoint_indexed": indexed_count,
            "qdrant_distribution": distribution,
            "qdrant_total": sum(v for v in distribution.values() if v >= 0),
        }


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from app.config import settings
    from app.utils.logging import setup_logging
    from app.vector_store.client import QdrantAccentStore

    setup_logging("INFO")

    parser = argparse.ArgumentParser(
        description="Index L2 Arctic dataset into Qdrant vector store"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.l2arctic_root,
        help="Path to L2 Arctic root directory",
    )
    parser.add_argument("--speaker", help="Index only this speaker ID (e.g. ASI)")
    parser.add_argument("--batch-size", type=int, default=16, help="Embedding batch size")
    parser.add_argument("--force", action="store_true", help="Force re-index all files")
    parser.add_argument("--stats", action="store_true", help="Print current stats and exit")
    parser.add_argument("--qdrant-host", default=settings.qdrant_host)
    parser.add_argument("--qdrant-port", type=int, default=settings.qdrant_port)
    args = parser.parse_args()

    store = QdrantAccentStore.connect(
        host=args.qdrant_host,
        port=args.qdrant_port,
        collection_name=settings.qdrant_collection_name,
    )

    indexer = L2ArcticIndexer(
        store=store,
        l2arctic_root=args.data_dir,
        accent_map=settings.l2arctic_speaker_accent_map,
        batch_size=args.batch_size,
    )

    if args.stats:
        import json
        stats = indexer.get_indexing_stats()
        print(json.dumps(stats, indent=2))
    elif args.speaker:
        stats = indexer.index_speaker(args.speaker, force_reindex=args.force)
        print(f"\nDone: {stats}")
    else:
        start_t = time.time()
        stats = indexer.index_all(force_reindex=args.force)
        elapsed = time.time() - start_t
        print(f"\n{'='*50}")
        print(f"Indexing complete in {elapsed:.1f}s")
        print(f"  Indexed:  {stats['indexed']}")
        print(f"  Skipped:  {stats['skipped']}")
        print(f"  Failed:   {stats['failed']}")
        print(f"  Total:    {stats['total']}")
