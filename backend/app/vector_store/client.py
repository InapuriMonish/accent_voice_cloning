"""
vector_store/client.py — Qdrant Vector Store Client
====================================================
Manages the Qdrant collection lifecycle: creation, deletion, health checks,
and schema migrations. All business logic is in indexer.py and retriever.py.

Collection schema:
    - Vector: float32[2048], cosine distance (HuBERT attentive pooling output)
    - Payload: accent, speaker_id, gender, text, audio_path, duration_s,
               l1_language, sample_rate, quality_score

Run standalone test (requires Qdrant running on localhost:6333):
    python -m app.vector_store.client --health
    python -m app.vector_store.client --reset
"""

from __future__ import annotations

from typing import Any, Optional

from app.utils.logging import get_logger

log = get_logger(__name__)

# Qdrant payload field names (constants to avoid typos across files)
FIELD_ACCENT = "accent"
FIELD_SPEAKER_ID = "speaker_id"
FIELD_GENDER = "gender"
FIELD_TEXT = "text"
FIELD_AUDIO_PATH = "audio_path"
FIELD_DURATION_S = "duration_s"
FIELD_L1_LANGUAGE = "l1_language"
FIELD_SAMPLE_RATE = "sample_rate"
FIELD_QUALITY_SCORE = "quality_score"
FIELD_SPLIT = "split"          # train | val | test
FIELD_FILE_ID = "file_id"      # e.g. "arctic_a0001"


class QdrantAccentStore:
    """
    Manages the Qdrant accent embedding collection.

    Thread-safe: QdrantClient handles connection pooling internally.

    Usage:
        store = QdrantAccentStore.connect()
        store.ensure_collection_exists(vector_dim=2048)
        info = store.collection_info()
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        api_key: Optional[str] = None,
        collection_name: str = "accent_embeddings",
        timeout: float = 30.0,
        use_grpc: bool = False,
        grpc_port: int = 6334,
    ):
        self._host = host
        self._port = port
        self._api_key = api_key
        self._collection_name = collection_name
        self._timeout = timeout
        self._use_grpc = use_grpc
        self._grpc_port = grpc_port
        self._client = None

    @classmethod
    def connect(
        cls,
        host: str = "localhost",
        port: int = 6333,
        api_key: Optional[str] = None,
        collection_name: str = "accent_embeddings",
        timeout: float = 30.0,
    ) -> "QdrantAccentStore":
        """
        Create a connected QdrantAccentStore instance.
        Verifies connectivity before returning.
        """
        store = cls(
            host=host,
            port=port,
            api_key=api_key,
            collection_name=collection_name,
            timeout=timeout,
        )
        store._get_client()  # Verify connection
        return store

    def _get_client(self):
        """Lazy-initialize and return the Qdrant client."""
        if self._client is not None:
            return self._client

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is required: pip install qdrant-client"
            ) from exc

        log.info(
            "Connecting to Qdrant",
            host=self._host,
            port=self._port,
            collection=self._collection_name,
        )

        self._client = QdrantClient(
            host=self._host,
            port=self._port,
            api_key=self._api_key,
            timeout=self._timeout,
            prefer_grpc=self._use_grpc,
            grpc_port=self._grpc_port if self._use_grpc else None,
        )

        # Verify connection
        try:
            self._client.get_collections()
            log.info("Qdrant connection established")
        except Exception as exc:
            self._client = None
            raise ConnectionError(
                f"Cannot connect to Qdrant at {self._host}:{self._port}. "
                "Start Qdrant: docker run -p 6333:6333 qdrant/qdrant"
            ) from exc

        return self._client

    def ensure_collection_exists(
        self,
        vector_dim: int = 2048,
        recreate: bool = False,
    ) -> bool:
        """
        Create the accent embeddings collection if it doesn't exist.

        Collection configuration:
        - Distance: Cosine (L2-normalized vectors → equivalent to dot product)
        - HNSW index: m=16, ef_construct=200 (high recall for audio retrieval)
        - Payload indexes on: accent, speaker_id, split (for filtered search)

        Args:
            vector_dim:  Dimension of accent embeddings (2048 for HuBERT attentive).
            recreate:    If True, delete existing collection first (DESTRUCTIVE).

        Returns:
            True if collection was created, False if already existed.
        """
        from qdrant_client.http.models import (
            Distance,
            VectorParams,
            HnswConfigDiff,
            OptimizersConfigDiff,
            PayloadSchemaType,
        )

        client = self._get_client()

        # Check if exists
        existing = [c.name for c in client.get_collections().collections]

        if self._collection_name in existing:
            if recreate:
                log.warning(
                    "Recreating collection — all existing data will be lost!",
                    collection=self._collection_name,
                )
                client.delete_collection(self._collection_name)
            else:
                log.info(
                    "Collection already exists",
                    collection=self._collection_name,
                    count=self._get_count_safe(),
                )
                return False

        log.info(
            "Creating Qdrant collection",
            collection=self._collection_name,
            vector_dim=vector_dim,
        )

        client.create_collection(
            collection_name=self._collection_name,
            vectors_config=VectorParams(
                size=vector_dim,
                distance=Distance.COSINE,
                on_disk=False,   # Keep in RAM for fast retrieval
            ),
            hnsw_config=HnswConfigDiff(
                m=16,              # More connections = higher recall, more memory
                ef_construct=200,  # Build-time quality (higher = slower build, better index)
                full_scan_threshold=1000,
                on_disk=False,
            ),
            optimizers_config=OptimizersConfigDiff(
                indexing_threshold=20000,    # Index when > 20k vectors
                memmap_threshold=100000,
            ),
        )

        # Create payload indexes for fast filtered search
        for field, schema_type in [
            (FIELD_ACCENT, PayloadSchemaType.KEYWORD),
            (FIELD_SPEAKER_ID, PayloadSchemaType.KEYWORD),
            (FIELD_SPLIT, PayloadSchemaType.KEYWORD),
            (FIELD_DURATION_S, PayloadSchemaType.FLOAT),
            (FIELD_QUALITY_SCORE, PayloadSchemaType.FLOAT),
        ]:
            client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field,
                field_schema=schema_type,
            )
            log.debug("Created payload index", field=field)

        log.info(
            "Collection created successfully",
            collection=self._collection_name,
            vector_dim=vector_dim,
        )
        return True

    def collection_info(self) -> dict[str, Any]:
        """Return collection statistics and configuration."""
        client = self._get_client()
        try:
            info = client.get_collection(self._collection_name)
            return {
                "name": self._collection_name,
                "vector_count": info.vectors_count or 0,
                "indexed_count": info.indexed_vectors_count or 0,
                "points_count": info.points_count or 0,
                "status": info.status.value if info.status else "unknown",
                "vector_dim": info.config.params.vectors.size if info.config else None,
                "distance": info.config.params.vectors.distance.value if info.config else None,
            }
        except Exception as exc:
            log.error("Failed to get collection info", error=str(exc))
            return {"name": self._collection_name, "error": str(exc)}

    def collection_exists(self) -> bool:
        """Check if the accent embeddings collection exists."""
        client = self._get_client()
        existing = [c.name for c in client.get_collections().collections]
        return self._collection_name in existing

    def health_check(self) -> dict[str, Any]:
        """Return Qdrant health status."""
        try:
            client = self._get_client()
            collections = client.get_collections()
            info = self.collection_info() if self.collection_exists() else {}
            return {
                "status": "healthy",
                "host": self._host,
                "port": self._port,
                "total_collections": len(collections.collections),
                "accent_collection": info,
            }
        except Exception as exc:
            return {
                "status": "unhealthy",
                "error": str(exc),
                "host": self._host,
                "port": self._port,
            }

    def get_accent_distribution(self) -> dict[str, int]:
        """
        Return count of indexed vectors per accent label.
        Useful for verifying dataset coverage before inference.
        """
        client = self._get_client()

        if not self.collection_exists():
            return {}

        from app.config import settings

        counts = {}
        for accent in settings.accent_labels:
            from qdrant_client.http.models import Filter, FieldCondition, MatchValue

            try:
                result = client.count(
                    collection_name=self._collection_name,
                    count_filter=Filter(
                        must=[FieldCondition(key=FIELD_ACCENT, match=MatchValue(value=accent))]
                    ),
                    exact=True,
                )
                counts[accent] = result.count
            except Exception as exc:
                log.warning("Failed to count accent", accent=accent, error=str(exc))
                counts[accent] = -1

        return counts

    def delete_by_speaker(self, speaker_id: str) -> int:
        """Delete all vectors for a specific speaker. Returns count deleted."""
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue

        client = self._get_client()
        result = client.delete(
            collection_name=self._collection_name,
            points_selector=Filter(
                must=[FieldCondition(key=FIELD_SPEAKER_ID, match=MatchValue(value=speaker_id))]
            ),
        )
        log.info("Deleted vectors for speaker", speaker_id=speaker_id)
        return getattr(result, "deleted", 0)

    def delete_collection(self) -> None:
        """Permanently delete the entire collection. Use with caution."""
        client = self._get_client()
        if self.collection_exists():
            client.delete_collection(self._collection_name)
            log.warning("Collection deleted", collection=self._collection_name)

    def _get_count_safe(self) -> int:
        try:
            info = self._get_client().get_collection(self._collection_name)
            return info.points_count or 0
        except Exception:
            return -1

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def client(self):
        """Expose raw Qdrant client for advanced operations."""
        return self._get_client()


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_store_instance: Optional[QdrantAccentStore] = None


def get_accent_store(
    host: str = "localhost",
    port: int = 6333,
    collection_name: str = "accent_embeddings",
) -> QdrantAccentStore:
    """Get the module-level Qdrant store singleton."""
    global _store_instance
    if _store_instance is None:
        _store_instance = QdrantAccentStore.connect(
            host=host, port=port, collection_name=collection_name
        )
    return _store_instance


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from app.utils.logging import setup_logging

    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Qdrant collection management")
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--reset", action="store_true", help="Delete and recreate collection")
    parser.add_argument("--distribution", action="store_true", help="Show accent distribution")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=6333)
    args = parser.parse_args()

    store = QdrantAccentStore(host=args.host, port=args.port)

    if args.health:
        import json
        print(json.dumps(store.health_check(), indent=2))

    if args.info:
        import json
        print(json.dumps(store.collection_info(), indent=2))

    if args.reset:
        confirm = input("⚠️  This will delete ALL indexed embeddings. Type 'yes' to confirm: ")
        if confirm.strip().lower() == "yes":
            store.ensure_collection_exists(vector_dim=2048, recreate=True)
            print("✅ Collection recreated")
        else:
            print("Aborted.")

    if args.distribution:
        import json
        dist = store.get_accent_distribution()
        print("\nAccent Distribution:")
        for accent, count in sorted(dist.items()):
            bar = "█" * min(count // 10, 50)
            print(f"  {accent:15s}: {count:5d}  {bar}")
        print(f"\n  Total: {sum(v for v in dist.values() if v >= 0)}")
