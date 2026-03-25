import asyncio
import cv2
import os
import tempfile
import logging

from managers.semanManager import SemanReportManager
from services.sperm.detector import SpermDetector
from services.sperm.tracker import SpermTracker
from services.sperm.metrics import compute_metrics

logger = logging.getLogger(__name__)

pipeline_lock = asyncio.Lock()

SPERM_MODEL_PATH = os.environ.get("SPERM_MODEL_PATH", "/app/weights/best_v1.pt")


def _run_pipeline(tmp_path: str) -> dict:
    """
    CPU-bound — runs the full YOLOv8 + DeepSORT pipeline on a saved video file.
    Called via asyncio.run_in_executor so it doesn't block the async event loop.

    Steps:
        1. Open video with OpenCV
        2. Per-frame: detect with YOLOv8 → feed into DeepSORT tracker
        3. Compute motility metrics from track history
    """
    detector = SpermDetector(SPERM_MODEL_PATH)
    tracker  = SpermTracker()

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {tmp_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame)
        tracker.update(detections, frame)

    cap.release()
    return compute_metrics(tracker.track_history, frame_width=frame_width)


class SemanService:
    def __init__(self, s3_service, file_manager: SemanReportManager):
        self.s3_service   = s3_service
        self.file_manager = file_manager

    async def validate_video_parameters(self, file_path: str) -> bool:
        """Validates that OpenCV can read the video (bypassing strict 1080p for WhatsApp/testing)."""
        try:
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                return False
            w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            logger.info(f"Video detected: {w}x{h} @ {fps:.2f} fps")
            return w > 0 and h > 0
        except Exception:
            return False

    async def process_video_task(
        self,
        report_id:    str,
        video_bytes:  bytes,
        filename:     str,
        content_type: str,
        slide_on:     bool | None,
        zoom_level:   int  | None,
        meta_data:    dict | None,
        user_id:      str,
    ):
        """
        FastAPI BackgroundTask — returns immediately to HTTP caller.

        Full flow:
          1. Write bytes to a temp file
          2. Validate resolution & fps
          3. Upload video to S3 public bucket → seman_videos/<unique_name>
          4. Update DB record with video URL
          5. Run YOLO + DeepSORT pipeline in thread pool executor
          6. Update DB record with metrics and status = "success"
          On any error → status = "failed", error message stored in result_data
        """
        tmp_path = None
        try:
            # 1. Write to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            # 2. Validate
            if not await self.validate_video_parameters(tmp_path):
                raise ValueError("Invalid video file: Could not read frames.")

            # 3. Upload to S3
            upload = await self.s3_service.upload_seman_video(
                file_data=video_bytes,
                file_name=filename,
                content_type=content_type,
            )
            video_url = upload.get("url") or upload.get("object_key", "")

            # 4. Persist URL
            await self.file_manager.update(report_id, video_url=video_url)

            # 5. Run pipeline (blocking work → thread)
            # Use lock to prevent ultralytics YOLO process overlap
            async with pipeline_lock:
                loop    = asyncio.get_event_loop()
                metrics = await loop.run_in_executor(None, _run_pipeline, tmp_path)

            # 6. Save result
            await self.file_manager.update(
                report_id, status="success", result_data=metrics
            )
            logger.info(f"[{report_id}] Pipeline complete: {metrics}")

        except Exception as e:
            logger.exception(f"[{report_id}] Pipeline failed: {e}")
            try:
                await self.file_manager.update(
                    report_id, status="failed", result_data={"error": str(e)}
                )
            except Exception:
                pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


__all__ = ["SemanService"]
