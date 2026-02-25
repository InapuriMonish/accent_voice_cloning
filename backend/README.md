# Accent Voice Cloning System — Backend Setup

## Prerequisites
- Python 3.11+
- Docker Desktop (for Qdrant, Redis, PostgreSQL, MinIO)
- Mac M-series or Linux (Windows not tested)

## Quick Start (6 Steps)

### 1. Clone & Install
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install webrtcvad   # Mac: may need: pip install webrtcvad-wheels
pip install psycopg2-binary   # Sync PostgreSQL driver for Celery
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env — set these values:
#   SECRET_KEY=<random 32+ char string>
#   L2ARCTIC_ROOT=/path/to/your/l2arctic/folder
```

### 3. Start Infrastructure Services
```bash
docker-compose up -d
# Verify all 4 services are healthy:
docker-compose ps
# Open Qdrant dashboard: http://localhost:6333/dashboard
```

### 4. Validate Your L2 Arctic Dataset
```bash
python -m data.preprocess_l2arctic --scan
# Review the readiness report
# Ensure: "DATASET READY FOR INDEXING" appears at the bottom
```

### 5. Index the Dataset (One-Time, ~2-4 hours)
```bash
# Test with one speaker first:
python -m app.vector_store.indexer --speaker ASI

# Then index everything:
python -m app.vector_store.indexer

# Verify coverage:
python -m app.vector_store.client --distribution
```

### 6. Start the Application
```bash
# Terminal 1: FastAPI API server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Celery worker (synthesis tasks)
celery -A app.tasks.workers worker --concurrency=2 --loglevel=info --queues=synthesis,default
```

**API Docs:** http://localhost:8000/docs  
**Health:** http://localhost:8000/api/v1/health  
**Qdrant Dashboard:** http://localhost:6333/dashboard  

---

## Test the Full Pipeline
```bash
# Requires: dataset indexed, API server running
python -m app.inference.pipeline \
    --voice /path/to/your_voice.wav \
    --accent hindi \
    --text "Hello, this is a test of the voice cloning system." \
    --output output.wav
```

## Individual Component Tests
```bash
# Audio utilities
python -m app.utils.audio --test /path/to/audio.wav

# Speaker encoder (ECAPA-TDNN)
python -m app.models.speaker_encoder.ecapa --test voice.wav

# Accent encoder (HuBERT)
python -m app.models.accent_encoder.hubert_encoder --test clip.wav

# Qdrant connection
python -m app.vector_store.client --health

# Accent retrieval (after indexing)
python -m app.vector_store.retriever --accent hindi --top-k 5

# Accent blending (after indexing)
python -m app.vector_store.retriever --accent hindi --blend arabic --ratio 0.4
```

---

## Architecture Overview

```
User Request (HTTP POST /voice/clone)
    │
    ▼
FastAPI Route (voice.py)
    │  Validates audio + accent + saves to MinIO + creates DB job
    │
    ▼
Celery Task (voice_clone.py)     ◄── Async worker process
    │  Downloads audio from MinIO
    │  Calls VoiceCloningPipeline.clone()
    │    ├── audio.py:     denoise + VAD + normalize
    │    ├── ecapa.py:     extract 192-dim speaker identity
    │    ├── retriever.py: query Qdrant for 8 accent references
    │    └── XTTS v2:      synthesize with user_voice + accent_refs
    │  Uploads output to MinIO
    │  Updates DB job as SUCCESS
    │  Publishes to Redis pub/sub
    │
    ▼
WebSocket (jobs.py)
    │  Subscribed to Redis pub/sub
    │  Streams progress to browser
    │
    ▼
Browser receives: { status: "SUCCESS", output_audio_url: "..." }
```

---

## File Structure
```
backend/
├── app/
│   ├── config.py              ← All settings (load from .env)
│   ├── main.py                ← FastAPI app + startup/shutdown
│   ├── dependencies.py        ← DI: pipeline, store, rate limiter
│   ├── api/v1/
│   │   ├── router.py          ← Aggregates all routers
│   │   └── routes/
│   │       ├── voice.py       ← POST /voice/clone, /analyze, /blend
│   │       ├── jobs.py        ← GET /jobs/{id}, WebSocket stream
│   │       ├── accents.py     ← GET /accents, /accents/{id}/samples
│   │       └── health.py      ← GET /health, /health/detailed
│   ├── db/
│   │   ├── session.py         ← Async SQLAlchemy engine + session
│   │   ├── models.py          ← ORM: SynthesisJob, AccentCatalog
│   │   └── crud.py            ← All DB read/write operations
│   ├── tasks/
│   │   ├── workers.py         ← Celery app configuration
│   │   └── voice_clone.py     ← Main synthesis Celery task
│   ├── inference/
│   │   └── pipeline.py        ← VoiceCloningPipeline orchestrator
│   ├── models/
│   │   ├── speaker_encoder/ecapa.py      ← ECAPA-TDNN wrapper
│   │   └── accent_encoder/hubert_encoder.py ← HuBERT-Large wrapper
│   ├── vector_store/
│   │   ├── client.py          ← Qdrant collection management
│   │   ├── indexer.py         ← L2 Arctic → Qdrant indexer
│   │   └── retriever.py       ← kNN accent retrieval + blending
│   └── utils/
│       ├── audio.py           ← Load/save/denoise/VAD/normalize
│       └── logging.py         ← Structlog structured logging
├── data/
│   ├── preprocess_l2arctic.py ← Dataset scanner + validator
│   └── l2arctic/              ← PUT YOUR DATASET HERE
├── .env.example
├── requirements.txt
└── docker-compose.yml          ← Qdrant + Redis + Postgres + MinIO
```
