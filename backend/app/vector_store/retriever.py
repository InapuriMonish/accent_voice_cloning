"""
vector_store/retriever.py — Accent Embedding RAG Retriever
===========================================================
Retrieves the most relevant accent reference audio clips from the Qdrant
vector store for conditioning XTTS v2 synthesis. This is the core RAG
component of the voice cloning pipeline.

Retrieval strategies:
1. Direct accent label lookup: query by accent payload filter + score threshold
2. Semantic vector search: find most similar embeddings to a query embedding
3. Hybrid: vector search within a filtered accent subset (best quality)
4. Accent blending: retrieve from two accents and interpolate

The retriever also loads the actual audio files from disk — XTTS v2 needs
the raw WAV files as speaker references, not just embeddings.

Run standalone test:
    python -m app.vector_store.retriever --accent hindi --top-k 5
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.utils.logging import get_logger
from app.vector_store.client import (
    FIELD_ACCENT,
    FIELD_AUDIO_PATH,
    FIELD_DURATION_S,
    FIELD_QUALITY_SCORE,
    FIELD_SPEAKER_ID,
    FIELD_SPLIT,
    FIELD_TEXT,
    QdrantAccentStore,
)

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AccentReference:
    """
    A single retrieved accent reference with metadata.
    These are passed directly to XTTS v2 as speaker conditioning.
    """
    file_id: str
    audio_path: str
    accent: str
    speaker_id: str
    score: float                     # Cosine similarity to query embedding
    duration_s: float
    quality_score: float
    text: str = ""
    audio: Optional[np.ndarray] = None  # Loaded audio (populated on demand)
    sample_rate: int = 22050

    @property
    def is_audio_loaded(self) -> bool:
        return self.audio is not None

    def load_audio(self, target_sr: int = 22050) -> np.ndarray:
        """Load and cache the audio from disk."""
        if self.audio is not None:
            return self.audio

        from app.utils.audio import load_audio
        audio, sr = load_audio(self.audio_path, target_sr=target_sr)
        self.audio = audio
        self.sample_rate = sr
        return audio


@dataclass
class AccentRetrievalResult:
    """
    Complete result of an accent retrieval query.
    Contains references and the aggregated accent embedding.
    """
    accent: str
    references: list[AccentReference]
    aggregated_embedding: Optional[np.ndarray] = None
    blend_info: Optional[dict] = None   # Set for blended accent queries

    @property
    def audio_paths(self) -> list[str]:
        """List of audio file paths (for XTTS v2 speaker_wav parameter)."""
        return [ref.audio_path for ref in self.references]

    @property
    def count(self) -> int:
        return len(self.references)

    @property
    def mean_score(self) -> float:
        if not self.references:
            return 0.0
        return sum(r.score for r in self.references) / len(self.references)

    @property
    def mean_quality(self) -> float:
        if not self.references:
            return 0.0
        return sum(r.quality_score for r in self.references) / len(self.references)

    def get_audio_arrays(self, target_sr: int = 22050) -> list[np.ndarray]:
        """Load and return all reference audio arrays."""
        return [ref.load_audio(target_sr) for ref in self.references]


# ─────────────────────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────────────────────

class AccentRetriever:
    """
    RAG retriever for accent reference audio clips.

    Provides multiple retrieval modes:
    - retrieve_by_accent(): Get top-K clips for a named accent
    - retrieve_similar(): Find clips similar to a query embedding
    - retrieve_blend(): Mix two accents at a given ratio
    - retrieve_diverse(): Maximize speaker diversity in results

    Usage:
        retriever = AccentRetriever(store)
        result = retriever.retrieve_by_accent("hindi", top_k=8)
        # result.audio_paths → pass to XTTS v2 speaker_wav
    """

    def __init__(
        self,
        store: QdrantAccentStore,
        default_top_k: int = 8,
        default_score_threshold: float = 0.65,
        min_duration_s: float = 3.0,
        split_filter: str = "train",
        enable_quality_rerank: bool = True,
    ):
        self._store = store
        self._default_top_k = default_top_k
        self._default_score_threshold = default_score_threshold
        self._min_duration_s = min_duration_s
        self._split_filter = split_filter
        self._enable_quality_rerank = enable_quality_rerank

        # Simple in-memory cache: (accent, top_k) → result
        self._cache: dict[str, AccentRetrievalResult] = {}
        self._cache_ttl_calls = 50   # Invalidate after N different queries

    def retrieve_by_accent(
        self,
        accent: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        exclude_speakers: Optional[list[str]] = None,
        required_speaker: Optional[str] = None,
        diversify: bool = True,
        use_cache: bool = True,
    ) -> AccentRetrievalResult:
        """
        Retrieve top-K accent reference clips for a named accent label.

        This uses Qdrant's payload filtering to get only clips from
        the requested accent group, then re-ranks by quality score.

        Args:
            accent:             Target accent label (e.g. "hindi", "mandarin").
            top_k:              Number of reference clips to retrieve.
            score_threshold:    Minimum quality score filter.
            exclude_speakers:   Speaker IDs to exclude (e.g., source speaker if known).
            required_speaker:   If set, ONLY retrieve from this specific speaker ID.
            diversify:          If True, ensure diverse speaker coverage in results.
            use_cache:          Use cached results for repeated same-accent queries.

        Returns:
            AccentRetrievalResult with top-K references and aggregated embedding.
        """
        top_k = top_k or self._default_top_k
        cache_key = f"{accent}:{top_k}:{diversify}"

        if use_cache and cache_key in self._cache:
            log.debug("Accent retrieval cache hit", accent=accent)
            return self._cache[cache_key]

        log.info("Retrieving accent references", accent=accent, top_k=top_k)

        from qdrant_client.http.models import Filter, FieldCondition, MatchValue, Range, ScrollRequest

        # Build Qdrant filter
        must_conditions = [
            FieldCondition(key=FIELD_ACCENT, match=MatchValue(value=accent)),
            FieldCondition(key=FIELD_DURATION_S, range=Range(gte=self._min_duration_s)),
        ]

        if self._split_filter:
            must_conditions.append(
                FieldCondition(key=FIELD_SPLIT, match=MatchValue(value=self._split_filter))
            )

        if required_speaker:
            must_conditions.append(
                FieldCondition(key=FIELD_SPEAKER_ID, match=MatchValue(value=required_speaker))
            )

        if exclude_speakers:
            # Qdrant "must_not" for speaker exclusion
            must_not = [
                FieldCondition(key=FIELD_SPEAKER_ID, match=MatchValue(value=spk))
                for spk in exclude_speakers
            ]
        else:
            must_not = []

        scroll_filter = Filter(must=must_conditions, must_not=must_not if must_not else None)

        # Fetch more than top_k for quality re-ranking and diversification
        fetch_limit = min(top_k * 5, 200)

        try:
            points, _ = self._store.client.scroll(
                collection_name=self._store.collection_name,
                scroll_filter=scroll_filter,
                limit=fetch_limit,
                with_payload=True,
                with_vectors=True,
            )
        except Exception as exc:
            log.error("Qdrant scroll failed", accent=accent, error=str(exc))
            raise RuntimeError(f"Failed to retrieve accent references for '{accent}': {exc}") from exc

        if not points:
            log.warning("No references found for accent", accent=accent)
            return AccentRetrievalResult(accent=accent, references=[])

        # Convert to AccentReference objects
        references = [self._point_to_reference(p) for p in points]

        # Quality re-ranking: sort by quality_score (desc)
        if self._enable_quality_rerank:
            references.sort(key=lambda r: r.quality_score, reverse=True)

        # Speaker diversification: ensure multiple speakers in top-K
        if diversify:
            references = self._diversify_speakers(references, top_k)
        else:
            references = references[:top_k]

        # Compute aggregated accent embedding (weighted by quality score)
        vectors = [p.vector for p in points if p.vector is not None]
        if vectors:
            weights = [ref.quality_score for ref in references]
            aggregated = self._aggregate_embeddings(vectors[:top_k], weights[:top_k])
        else:
            aggregated = None

        result = AccentRetrievalResult(
            accent=accent,
            references=references,
            aggregated_embedding=aggregated,
        )

        # Cache
        self._cache[cache_key] = result
        if len(self._cache) > self._cache_ttl_calls:
            self._cache.pop(next(iter(self._cache)))

        log.info(
            "Accent retrieval complete",
            accent=accent,
            returned=len(references),
            mean_quality=round(result.mean_quality, 3),
            unique_speakers=len({r.speaker_id for r in references}),
        )
        return result

    def retrieve_similar(
        self,
        query_embedding: np.ndarray,
        accent: Optional[str] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> AccentRetrievalResult:
        """
        Retrieve clips most similar to a query embedding vector.
        Optionally filtered by accent label.

        This is used when a user provides a reference voice and we want to
        find L2 Arctic clips that are acoustically similar — useful for
        finding the right "flavor" of an accent that matches the user's
        prosodic style.

        Args:
            query_embedding:  Normalized query accent embedding [2048].
            accent:           Optional accent filter.
            top_k:            Number of results.
            score_threshold:  Minimum cosine similarity.

        Returns:
            AccentRetrievalResult with semantically similar references.
        """
        top_k = top_k or self._default_top_k
        threshold = score_threshold or self._default_score_threshold

        log.info(
            "Semantic accent retrieval",
            accent=accent or "any",
            top_k=top_k,
        )

        from qdrant_client.http.models import Filter, FieldCondition, MatchValue, Range

        # Build optional filter
        must_conditions = [
            FieldCondition(key=FIELD_DURATION_S, range=Range(gte=self._min_duration_s)),
        ]
        if accent:
            must_conditions.append(
                FieldCondition(key=FIELD_ACCENT, match=MatchValue(value=accent))
            )
        if self._split_filter:
            must_conditions.append(
                FieldCondition(key=FIELD_SPLIT, match=MatchValue(value=self._split_filter))
            )

        try:
            results = self._store.client.search(
                collection_name=self._store.collection_name,
                query_vector=query_embedding.tolist(),
                query_filter=Filter(must=must_conditions),
                limit=top_k * 2,  # Over-fetch for quality filtering
                score_threshold=threshold,
                with_payload=True,
                with_vectors=True,
            )
        except Exception as exc:
            log.error("Vector search failed", error=str(exc))
            raise RuntimeError(f"Vector search failed: {exc}") from exc

        references = [
            self._scored_point_to_reference(r) for r in results
        ]
        references = self._diversify_speakers(references, top_k)

        detected_accent = references[0].accent if references else (accent or "unknown")

        vectors = [r.vector for r in results if r.vector is not None]
        aggregated = self._aggregate_embeddings(
            vectors[:top_k],
            [ref.score for ref in references[:top_k]],
        ) if vectors else None

        return AccentRetrievalResult(
            accent=detected_accent,
            references=references,
            aggregated_embedding=aggregated,
        )

    def retrieve_blend(
        self,
        accent_a: str,
        accent_b: str,
        blend_ratio: float = 0.5,
        top_k: Optional[int] = None,
    ) -> AccentRetrievalResult:
        """
        Retrieve a blend of two accent profiles.

        blend_ratio=0.0 → pure accent_a
        blend_ratio=0.5 → 50/50 mix
        blend_ratio=1.0 → pure accent_b

        Both accent groups are retrieved, then their aggregated embeddings
        are interpolated. The audio references are drawn proportionally.

        Args:
            accent_a:      First accent label.
            accent_b:      Second accent label.
            blend_ratio:   0.0 = full accent_a, 1.0 = full accent_b.
            top_k:         Total number of references to return.

        Returns:
            AccentRetrievalResult with blended references and embedding.
        """
        top_k = top_k or self._default_top_k
        blend_ratio = float(np.clip(blend_ratio, 0.0, 1.0))

        log.info(
            "Blending accents",
            accent_a=accent_a,
            accent_b=accent_b,
            ratio=blend_ratio,
        )

        n_b = max(1, int(top_k * blend_ratio))
        n_a = max(1, top_k - n_b)

        result_a = self.retrieve_by_accent(accent_a, top_k=n_a * 2, use_cache=True)
        result_b = self.retrieve_by_accent(accent_b, top_k=n_b * 2, use_cache=True)

        # Proportionally select references from each
        refs_a = result_a.references[:n_a]
        refs_b = result_b.references[:n_b]
        combined_refs = refs_a + refs_b

        # Blend the aggregated embeddings
        if result_a.aggregated_embedding is not None and result_b.aggregated_embedding is not None:
            emb_a = result_a.aggregated_embedding
            emb_b = result_b.aggregated_embedding
            blended = (1 - blend_ratio) * emb_a + blend_ratio * emb_b
            # Re-normalize
            norm = np.linalg.norm(blended)
            if norm > 1e-8:
                blended = blended / norm
        else:
            blended = None

        blend_label = f"{accent_a}_{accent_b}_{int(blend_ratio*100)}"

        return AccentRetrievalResult(
            accent=blend_label,
            references=combined_refs,
            aggregated_embedding=blended,
            blend_info={
                "accent_a": accent_a,
                "accent_b": accent_b,
                "blend_ratio": blend_ratio,
                "n_from_a": len(refs_a),
                "n_from_b": len(refs_b),
            },
        )

    def list_available_accents(self) -> dict[str, int]:
        """Return all indexed accent labels with their clip counts."""
        return self._store.get_accent_distribution()

    def verify_accent_coverage(self, required_accents: list[str], min_clips: int = 5) -> dict:
        """
        Verify that sufficient data is indexed for all required accents.
        Call this at application startup to fail fast if indexing is incomplete.

        Returns:
            Dict with coverage status per accent.
        """
        distribution = self.list_available_accents()
        coverage = {}

        for accent in required_accents:
            count = distribution.get(accent, 0)
            coverage[accent] = {
                "count": count,
                "sufficient": count >= min_clips,
                "status": "ok" if count >= min_clips else "insufficient",
            }

        all_ok = all(v["sufficient"] for v in coverage.values())
        log.info(
            "Accent coverage check",
            all_sufficient=all_ok,
            accents_checked=len(required_accents),
        )
        return {"all_sufficient": all_ok, "accents": coverage}

    # ─────────────────────────────────────────────────────────────────────────
    # Private Methods
    # ─────────────────────────────────────────────────────────────────────────

    def _point_to_reference(self, point) -> AccentReference:
        """Convert a Qdrant scroll result point to AccentReference."""
        payload = point.payload or {}
        return AccentReference(
            file_id=payload.get(FIELD_TEXT, str(point.id)),
            audio_path=payload.get(FIELD_AUDIO_PATH, ""),
            accent=payload.get(FIELD_ACCENT, "unknown"),
            speaker_id=payload.get(FIELD_SPEAKER_ID, "unknown"),
            score=payload.get(FIELD_QUALITY_SCORE, 0.5),
            duration_s=payload.get(FIELD_DURATION_S, 0.0),
            quality_score=payload.get(FIELD_QUALITY_SCORE, 0.5),
            text=payload.get(FIELD_TEXT, ""),
        )

    def _scored_point_to_reference(self, scored_point) -> AccentReference:
        """Convert a Qdrant search result (with score) to AccentReference."""
        payload = scored_point.payload or {}
        return AccentReference(
            file_id=payload.get("file_id", str(scored_point.id)),
            audio_path=payload.get(FIELD_AUDIO_PATH, ""),
            accent=payload.get(FIELD_ACCENT, "unknown"),
            speaker_id=payload.get(FIELD_SPEAKER_ID, "unknown"),
            score=float(scored_point.score),
            duration_s=payload.get(FIELD_DURATION_S, 0.0),
            quality_score=payload.get(FIELD_QUALITY_SCORE, 0.5),
            text=payload.get(FIELD_TEXT, ""),
        )

    def _diversify_speakers(
        self,
        references: list[AccentReference],
        target_k: int,
    ) -> list[AccentReference]:
        """
        Select top_k references while maximizing speaker diversity.
        Prevents over-representation of a single speaker in the reference set.

        Strategy: round-robin selection across speakers (sorted by quality).
        """
        if len(references) <= target_k:
            return references

        # Group by speaker
        by_speaker: dict[str, list[AccentReference]] = {}
        for ref in references:
            by_speaker.setdefault(ref.speaker_id, []).append(ref)

        # Each speaker's refs are already quality-sorted (since input is sorted)
        selected = []
        speakers = list(by_speaker.keys())
        speaker_indices = {spk: 0 for spk in speakers}

        # Round-robin: take one from each speaker in turn
        while len(selected) < target_k:
            added_any = False
            for spk in speakers:
                if len(selected) >= target_k:
                    break
                idx = speaker_indices[spk]
                if idx < len(by_speaker[spk]):
                    selected.append(by_speaker[spk][idx])
                    speaker_indices[spk] += 1
                    added_any = True
            if not added_any:
                break

        return selected

    def _aggregate_embeddings(
        self,
        vectors: list[list[float]],
        weights: Optional[list[float]] = None,
    ) -> np.ndarray:
        """Weighted average of embedding vectors, L2 normalized."""
        arr = np.array(vectors, dtype=np.float32)

        if weights is not None and len(weights) == len(vectors):
            w = np.array(weights, dtype=np.float32)
            w = w / (w.sum() + 1e-8)
            aggregated = np.average(arr, axis=0, weights=w)
        else:
            aggregated = arr.mean(axis=0)

        norm = np.linalg.norm(aggregated)
        if norm > 1e-8:
            aggregated = aggregated / norm

        return aggregated.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# CLI Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import json
    from app.config import settings
    from app.utils.logging import setup_logging
    from app.vector_store.client import QdrantAccentStore

    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Test accent retriever")
    parser.add_argument("--accent", required=True, help="Accent to retrieve (e.g. hindi)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--blend", help="Second accent for blending")
    parser.add_argument("--ratio", type=float, default=0.5, help="Blend ratio")
    parser.add_argument("--list", action="store_true", help="List all available accents")
    parser.add_argument("--coverage", action="store_true", help="Check accent coverage")
    args = parser.parse_args()

    store = QdrantAccentStore.connect(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection_name=settings.qdrant_collection_name,
    )
    retriever = AccentRetriever(store)

    if args.list:
        dist = retriever.list_available_accents()
        print("\nAvailable Accents:")
        for accent, count in sorted(dist.items()):
            bar = "█" * (count // 5)
            print(f"  {accent:15s}: {count:5d}  {bar}")

    elif args.coverage:
        result = retriever.verify_accent_coverage(settings.accent_labels)
        print(json.dumps(result, indent=2))

    elif args.blend:
        result = retriever.retrieve_blend(args.accent, args.blend, args.ratio, args.top_k)
        print(f"\n{'='*55}")
        print(f"BLEND: {args.accent} ({1-args.ratio:.0%}) + {args.blend} ({args.ratio:.0%})")
        print(f"{'='*55}")
        for i, ref in enumerate(result.references):
            print(f"  [{i+1}] {ref.speaker_id} ({ref.accent}) q={ref.quality_score:.2f} {ref.audio_path}")
        print(f"\nEmbedding dim: {result.aggregated_embedding.shape if result.aggregated_embedding is not None else 'None'}")

    else:
        result = retriever.retrieve_by_accent(args.accent, top_k=args.top_k)
        print(f"\n{'='*55}")
        print(f"Accent: {args.accent} — {result.count} references retrieved")
        print(f"{'='*55}")
        for i, ref in enumerate(result.references):
            print(f"  [{i+1}] Speaker: {ref.speaker_id:8s} | Quality: {ref.quality_score:.3f} | "
                  f"Duration: {ref.duration_s:.1f}s | Path: {Path(ref.audio_path).name}")
        print(f"\nMean quality:        {result.mean_quality:.3f}")
        print(f"Unique speakers:     {len({r.speaker_id for r in result.references})}")
        print(f"Aggregated emb dim:  {result.aggregated_embedding.shape if result.aggregated_embedding is not None else 'None'}")
