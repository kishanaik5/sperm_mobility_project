# Gau-Seaman: Semen Analysis Microservice

Gau-Seaman is a dedicated containerized microservice for analyzing semen videos. It features a lightweight FastAPI application for handling client requests and an asynchronous Celery background worker for running heavy Machine Learning inferences (YOLOv8 + DeepSORT object tracking).

## Architecture

The project is decoupled into two primary components to optimize performance and deployment scalability:

1. **FastAPI Web API (`app.py`)**: 
   - Handles `multipart/form-data` uploads of semen sample videos.
   - Generates and stores initial database records.
   - Enqueues processing tasks to the background worker.
   - Provides REST endpoints to poll report status and fetch historical analysis data.
2. **Celery Worker (`worker.py`)**: 
   - Listens to a strict FIFO Redis queue (`seman_fifo`).
   - Downloads videos from S3 securely.
   - Executes the heavy ML Pipeline: **SpermDetector (YOLOv8)** + **SpermTracker (DeepSORT)** frame by frame at native resolution.
   - Computes movement metrics and updates the database record upon completion or failure.
   - Actively manages its own RAM (aggressive Garbage Collection, freeing PyTorch caches) to run reliably on resource-constrained environments (e.g., 2vCPU / 4GB RAM).

### External Dependencies
* **PostgreSQL (asyncpg):** Persistent storage of analysis reports and configuration. (Leverages `SharedBackend` schemas).
* **Redis:** Acts as the message broker for Celery and state backend.
* **AWS S3:** Video storage.
* **Weights:** `best_v1.pt` YOLOv8 weights are stored in the `/weights/` folder.

## Key Technologies
- **Python 3.10+**
- **Web**: FastAPI, Uvicorn, SQLAlchemy (Async)
- **Background**: Celery, Redis
- **ML**: PyTorch (CPU-optimized), Ultralytics (YOLOv8), OpenCV (headless), Deep-Sort-Realtime

## API Endpoints

All client requests are routed under `/api/v1/`:

### 1. Upload Video
**`POST /api/v1/`**
- **Description:** Submit a `.mp4` video for semen analysis. This endpoint returns a `report_id` immediately while the video is processed in the background.
- **Content-Type:** `multipart/form-data`
- **Fields:**
  - `video` (File): The video file.
  - `slide_on` (String, Optional): Indicator if a slide is used.
  - `zoom_level` (String, Optional): The zoom multiplier.
  - `meta_data` (String, Optional): JSON string with additional metadata.
- **Response:** `202 Accepted` with `{ "report_id": "...", "status": "processing" }`

### 2. Poll Report Status
**`GET /api/v1/{report_id}`**
- **Description:** Get the status and final metrics of a specific report.
- **Response:** The full report record. Status will transition from `processing` to `success` or `failed`.

### 3. Get Analysis History
**`GET /api/v1/history`**
- **Description:** Returns a list of all reports for the authenticated user, sorted by newest first.

*Note: There are also `/admin` endpoints for system health checks and API key management.*

## Local Setup & Development

### 1. Environment Configuration
Create a `.env` file at the root combining parameters for database, S3, and Celery. See the `config.py` definitions for all required keys:
```dotenv
DB_HOST=localhost
DB_USER=postgres
DB_PASSWORD=secret
DB_NAME=semen_db

SEMEN_S3_ACCESS_KEY=your_key
SEMEN_S3_SECRET_ACCESS_KEY=your_secret
SEMEN_S3_PUBLIC_BUCKET=your_bucket

REDIS_URL=redis://localhost:6379/0
```

### 2. Run the Application locally
**Install dependencies:**
```bash
pip install -r requirements.txt
pip install -r SharedBackend/requirements.txt
```

**Start the Web API:**
```bash
uvicorn app.app:app --host localhost --port 8080 --reload
```

**Start the Celery Worker:**
```bash
# In another terminal window
cd app
celery -A worker.celery_app worker --loglevel=info --queues=seman_fifo -c 1
```

## Docker Deployment (ECS / Fargate)

The microservice provides custom Jenkinsfiles and Dockerfiles optimized for splitting the web and worker layers:
- **`Dockerfile`**: Builds a lean API image utilizing multi-stage builds and CPU-only PyTorch wheels to dramatically reduce image size.
- **`Dockerfile-worker`**: Similar base but configured precisely as the Celery entrypoint.

Ensure both containers share the same database and Redis configuration in production. The worker should be scaled depending on the expected incoming video load, as it handles videos sequentially one-by-one (`worker_prefetch_multiplier=1`) to conserve memory.
