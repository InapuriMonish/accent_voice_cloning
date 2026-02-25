"""
db/session.py — Async Database Session Management
==================================================
Provides the async SQLAlchemy engine, session factory, and the
dependency-injectable session for FastAPI route handlers.

Design:
- Single engine created once at app startup (not per-request)
- NullPool used for async compatibility on Mac (no fork-safety issues)
- Each request gets its own session via dependency injection
- Session auto-committed and auto-closed via async context manager

Connection pooling:
- pool_size=20: max simultaneous DB connections kept warm
- max_overflow=10: allows burst up to 30 total connections
- pool_pre_ping=True: validates connection before use (handles stale connections)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.utils.logging import get_logger

log = get_logger(__name__)

# ── Declarative Base ──────────────────────────────────────────────────────────
# All ORM models inherit from this. Import it in models.py.

class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


# ── Module-level engine and session factory ────────────────────────────────────
# Initialized once in app lifespan (main.py), reused everywhere.

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def init_db_engine(database_url: str, pool_size: int = 20, max_overflow: int = 10) -> AsyncEngine:
    """
    Create and configure the async SQLAlchemy engine.
    Call this ONCE in app startup lifespan.

    Args:
        database_url: PostgreSQL async URL (postgresql+asyncpg://...)
        pool_size:    Permanent pool connections
        max_overflow: Additional burst connections allowed

    Returns:
        Configured AsyncEngine
    """
    global _engine, _session_factory

    log.info("Initializing database engine", url=database_url.split("@")[-1])  # hide credentials

    _engine = create_async_engine(
        database_url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,          # Test connection before checkout
        pool_recycle=3600,           # Recycle connections every hour
        echo=False,                  # Set True only for SQL debugging
    )

    _session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,      # Don't expire objects after commit (safer for async)
        autocommit=False,
        autoflush=False,
    )

    log.info("Database engine ready")
    return _engine


def get_engine() -> AsyncEngine:
    if _engine is None:
        raise RuntimeError("Database engine not initialized. Call init_db_engine() at startup.")
    return _engine


async def create_all_tables() -> None:
    """Create all tables defined in ORM models. Called at startup."""
    engine = get_engine()
    async with engine.begin() as conn:
        # Import models so Base.metadata is populated
        from app.db import models  # noqa: F401
        await conn.run_sync(Base.metadata.create_all)
    log.info("Database tables created/verified")


async def drop_all_tables() -> None:
    """Drop all tables. Use ONLY in tests."""
    engine = get_engine()
    async with engine.begin() as conn:
        from app.db import models  # noqa: F401
        await conn.run_sync(Base.metadata.drop_all)


async def close_db_engine() -> None:
    """Dispose the engine connection pool. Called at app shutdown."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        log.info("Database engine closed")


# ── Session Dependency ─────────────────────────────────────────────────────────

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields an async database session.
    Session is automatically committed on success, rolled back on error,
    and always closed.

    Usage in route handlers:
        async def my_route(db: AsyncSession = Depends(get_db)):
            ...
    """
    if _session_factory is None:
        raise RuntimeError("Session factory not initialized.")

    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def get_db_context() -> AsyncGenerator[AsyncSession, None]:
    """
    Context manager version for use outside of FastAPI (e.g., in Celery tasks).

    Usage:
        async with get_db_context() as db:
            await crud.update_job(db, job_id, status="SUCCESS")
    """
    if _session_factory is None:
        raise RuntimeError("Session factory not initialized.")

    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
