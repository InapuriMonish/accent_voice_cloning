"""
utils/logging.py — Structured Logging Setup
============================================
Provides a consistent, context-aware logger across the entire application.
Uses structlog for machine-readable JSON logs in production and
human-readable colored logs in development.

Usage:
    from app.utils.logging import get_logger
    log = get_logger(__name__)
    log.info("Processing audio", speaker_id="ASI", duration_s=4.2)
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, Processor


def _drop_color_message_key(
    logger: Any, method: str, event_dict: EventDict
) -> EventDict:
    """Remove `color_message` added by uvicorn — not needed in structured logs."""
    event_dict.pop("color_message", None)
    return event_dict


def _add_app_context(
    logger: Any, method: str, event_dict: EventDict
) -> EventDict:
    """Inject app-level context into every log line."""
    event_dict.setdefault("service", "accent-voice-cloning")
    return event_dict


def setup_logging(log_level: str = "INFO", json_logs: bool = False) -> None:
    """
    Configure structlog and stdlib logging to work together.
    Call once at application startup in main.py.

    Args:
        log_level: DEBUG | INFO | WARNING | ERROR | CRITICAL
        json_logs: If True, output newline-delimited JSON (production).
                   If False, output colored console output (development).
    """
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        _drop_color_message_key,
        _add_app_context,
    ]

    if json_logs:
        # Production: newline-delimited JSON for log aggregators (ELK, Datadog)
        processors: list[Processor] = [
            *shared_processors,
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Development: rich colored console output
        processors = [
            *shared_processors,
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(log_level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Intercept stdlib logging so third-party libs (uvicorn, celery) also flow
    # through structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=logging.getLevelName(log_level.upper()),
    )

    # Redirect uvicorn access logs through structlog
    for uvicorn_logger in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(uvicorn_logger).handlers = []
        logging.getLogger(uvicorn_logger).propagate = True


def get_logger(name: str) -> structlog.BoundLogger:
    """
    Return a context-aware logger for the given module.

    Args:
        name: Typically __name__ of the calling module.

    Returns:
        A structlog BoundLogger that supports keyword arguments as
        structured fields: log.info("done", duration_ms=42)
    """
    return structlog.get_logger(name)
