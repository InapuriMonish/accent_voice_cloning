"""
api/v1/router.py — API Version 1 Router
========================================
Aggregates all v1 route modules into a single router
that gets mounted at /api/v1 in main.py.
"""

from fastapi import APIRouter

from app.api.v1.routes.voice import router as voice_router
from app.api.v1.routes.accents import router as accents_router, audio_router
from app.api.v1.routes.jobs import router as jobs_router
from app.api.v1.routes.health import router as health_router, metrics_router

api_v1_router = APIRouter(prefix="/api/v1")

api_v1_router.include_router(voice_router)
api_v1_router.include_router(accents_router)
api_v1_router.include_router(audio_router)
api_v1_router.include_router(jobs_router)
api_v1_router.include_router(health_router)
api_v1_router.include_router(metrics_router)
