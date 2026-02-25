# 🗣️ Accent Voice Cloning System (Backend API)

Welcome to the **Accent Voice Cloning System**! This repository contains the complete backend infrastructure for a state-of-the-art AI application that allows users to clone their voice and speak in entirely different accents (e.g., Hindi, Korean, Arabic, Mandarin, and Spanish).

This README is designed to explain **what this project does, how it works behind the scenes, and the technology powering it**, even if you don't have a technical background!

---

## 🌟 What does this project do?

Imagine you record a 5-second audio clip of yourself speaking in English. 
Normally, an AI voice cloner will copy your exact voice and your exact accent. But what if you wanted to keep your unique voice signature (your pitch, tone, and timbre) while perfectly mimicking the speaking rhythm, melody, and style of a native **Korean** or **Hindi** speaker?

That is exactly what this REST API does.

You provide:
1. **Your voice audio file** (just a few seconds)
2. **A target accent** (e.g., "Hindi")
3. **The text you want to say**

The system processes this in the background and returns a professionally generated, ultra-realistic audio file of **YOU** speaking that text with a gorgeous, authentic **Hindi accent**.

---

## 🧠 How does the AI work under the hood?

The backend follows a fascinating, multi-step pipeline (often called "RAG" - Retrieval-Augmented Generation) every time an audio cloning request is fired:

1. **🧹 Cleaning the Audio (Pre-processing):**
   When the audio hits our servers, the system immediately scrubs it for background noise and trims away any silent pauses.

2. **🧬 Extracting your "Vocal DNA":**
   The AI analyzes the file to extract your *speaker embedding*—a mathematical representation of what makes your voice uniquely yours. 

3. **🔎 Hunting for the Accent (Qdrant Database):**
   This is where the magic happens! We have a massively fast database containing over **24,000 tiny clips** of native speakers. When you ask for a "Korean" accent, the system queries this database to instantly find the absolute best 6 audio references of native Korean speakers. 

4. **🧪 Blending the DNA with the Accent (XTTS v2):**
   Using a powerful Generative AI model called **XTTS v2**, the system performs a highly complex "Orthogonal Blend". It takes your Vocal DNA and perfectly injects the "Style" and "Rhythm" embeddings from those 6 Korean reference clips.

5. **🎧 The Final Output:**
   The AI synthesizes the text, normalizes the audio volume, and saves the final file—delivering you a voice clone that sounds undeniably like you, but with a flawless new accent!

---

## 🏗️ The Technology Stack

This robust backend is built like a modern, enterprise-grade application. Here is what is running the show:

* **FastAPI (Python):** The brain of the operation. It receives the web requests and acts as the central traffic controller.
* **Celery & Redis:** AI generation takes time (sometimes 20-30 seconds). Instead of freezing the server while the AI thinks, FastAPI hands the job off to Celery (a background worker) and Redis (a message broker), allowing the server to accept thousands of other requests concurrently.
* **Qdrant:** The lightning-fast "Vector Database" that permanently stores and instantly retrieves our 24,000+ accent reference clips.
* **PostgreSQL:** The traditional database that keeps track of user jobs, statuses (Queued, Processing, Finished), and system metadata.
* **MinIO:** An AWS S3-compatible file storage system that securely stores all the uploaded audio files and the finalized AI-generated outputs.
* **Docker:** All of these individual puzzle pieces are neatly wrapped in Docker containers so they can be launched anywhere seamlessly.

---

## 🚀 How to Run the Backend Locally

If you are a developer looking to test the API locally, everything is orchestrated via Docker. 

### Prerequisites:
- Docker Desktop installed
- Python 3.10+ (for running the Celery workers locally, though they can be containerized too)

### Step 1: Start the Databases
Open your terminal and run:
```bash
docker-compose up -d
```
*This instantly spins up PostgreSQL, Redis, Qdrant, and MinIO in the background!*

### Step 2: Set up the Python Environment
```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 3: Start the Main FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 4: Start the Background AI Worker (Celery)
*In a new terminal tab (within the backend folder):*
```bash
celery -A app.tasks.workers worker --pool=solo --loglevel=info --queues=synthesis,default
```

---

## 📡 Core API Endpoints

Once the server is running, you can access the interactive documentation at:
**`http://localhost:8000/docs`**

* `POST /api/v1/voice/clone`: Upload your audio, select an accent, type text, and submit the AI generation job.
* `GET /api/v1/jobs/{job_id}`: Check the exact status of your processing job.
* `POST /api/v1/voice/analyze`: Upload an audio clip and the AI will analyze the voice and mathematically determine what accent it is!

---

*This system was engineered with an absolute focus on uncompromised audio quality and scalable background processing. Enjoy experimenting with your new voices!* 🎤✨
