import os
import gc
import asyncio
import tempfile
import urllib.request
import logging
import cv2
import ssl

import torch
from celery import Celery
from celery.signals import task_postrun

from config import get_settings, get_engine
from managers.semanManager import SemanReportManager
from services.sperm.detector import SpermDetector
from services.sperm.tracker import SpermTracker
from services.sperm.metrics import compute_metrics

settings = get_settings()

celery_app = Celery(
    "seman_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend
)

# ── FIFO + Resource Configuration ─────────────────────────────────────────────
celery_app.conf.update(
    # Serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Kolkata",
    enable_utc=True,

    # FIFO: Never pre-fetch, always one task at a time (strict FIFO ordering)
    worker_prefetch_multiplier=1,
    task_acks_late=True,

    # Task timeouts (read from env so it can be tuned per instance)
    # soft_limit: raises SoftTimeLimitExceeded, allowing graceful DB update
    # time_limit:  SIGKILL — hard stop (set 60s above soft)
    task_soft_time_limit=int(os.getenv("CELERY_TASK_SOFT_TIME_LIMIT", 480)),
    task_time_limit=int(os.getenv("CELERY_TASK_TIME_LIMIT", 540)),

    # Redis stream reliability: keep results briefly then auto-expire
    result_expires=3600,  # 1 hour

    # TLS / SSL requirements conditionally loaded
    broker_use_ssl={"ssl_cert_reqs": ssl.CERT_NONE} if settings.celery_broker_url.startswith("rediss://") else None,
    redis_backend_use_ssl={"ssl_cert_reqs": ssl.CERT_NONE} if settings.celery_result_backend.startswith("rediss://") else None,

    # Use only the default queue — predictable FIFO via Redis list
    task_default_queue="seman_fifo",
    task_queues={"seman_fifo": {"exchange": "seman_fifo", "routing_key": "seman_fifo"}},
    task_routes={"process_seman_video": {"queue": "seman_fifo"}},
)

SPERM_MODEL_PATH = os.environ.get("SPERM_MODEL_PATH", "/app/weights/best_v1.pt")

logger = logging.getLogger(__name__)


# ── Post-task cache clear —— fires after EVERY task completion/failure ────────
@task_postrun.connect
def release_memory_after_task(sender=None, **kwargs):
    """
    Aggressively free Python heap and PyTorch CPU cache after each video.
    Prevents RAM accumulation between FIFO jobs on a low-RAM instance.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("[worker] Memory released after task.")


async def _update_report(report_id: str, status: str, result_data: dict = None):
    """Async DB update helper — runs in a fresh event loop from the sync Celery task."""
    engine = get_engine()
    manager = SemanReportManager(engine)
    kwargs = {"status": status}
    if result_data is not None:
        kwargs["result_data"] = result_data
    try:
        await manager.update(report_id, **kwargs)
    finally:
        await engine.dispose()


@celery_app.task(bind=True, name="process_seman_video")
def process_video_task(self, report_id: str, video_url: str):
    """
    Celery FIFO Background Worker.
    Downloads video via S3 URL → runs optimized YOLOv8+DeepSORT pipeline → updates DB.
    All heavy objects (model, cap, tracker) are explicitly deleted so the GC can
    reclaim memory before the next queued task starts.
    """
    tmp_path  = None
    detector  = None
    tracker   = None
    cap       = None

    try:
        # ── 1. Download video ────────────────────────────────────────────────
        logger.info(f"[{report_id}] Downloading video from {video_url}...")
        
        # Safely quote the URL to handle spaces (e.g., 'WhatsApp Video ... .mp4')
        import urllib.parse
        safe_url = urllib.parse.quote(video_url, safe="%/:=&?~#+!$,;'@()*[]")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            req = urllib.request.Request(safe_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as response:
                tmp.write(response.read())
            tmp_path = tmp.name

        # ── 2. ML Pipeline ───────────────────────────────────────────────────
        logger.info(f"[{report_id}] Starting ML pipeline...")
        detector = SpermDetector(SPERM_MODEL_PATH)
        tracker  = SpermTracker()

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {tmp_path}")

        # Process every frame at native resolution to maximize accuracy,
        # exactly matching your successful local frame-by-frame script.
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_width = original_width if original_width > 0 else 1920

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run detection on every frame without downscaling
            # (Ultralytics handles its own internal letterbox scaling automatically)
            detections = detector.detect(frame)

            # Track every frame for smooth Kalman filter predictions
            tracker.update(detections, frame)

        metrics = compute_metrics(tracker.track_history, frame_width=frame_width)
        logger.info(f"[{report_id}] Pipeline complete: {metrics}")

        # ── 3. Persist result ────────────────────────────────────────────────
        asyncio.run(_update_report(report_id, "success", metrics))
        return metrics

    except Exception as e:
        logger.exception(f"[{report_id}] Pipeline failed: {e}")
        asyncio.run(_update_report(report_id, "failed", {"error": str(e)}))
        raise

    finally:
        # ── Explicit resource cleanup — critical for low-RAM instances ────────
        if cap is not None:
            cap.release()

        # Delete large ML objects explicitly so the GC can reclaim immediately
        del detector, tracker, cap

        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

        gc.collect()  # force immediate reclaim (task_postrun will do it again)
        logger.info(f"[{report_id}] Temp file removed and local memory freed.")
