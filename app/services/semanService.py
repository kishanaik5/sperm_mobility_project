import os
import logging

from managers.semanManager import SemanReportManager

logger = logging.getLogger(__name__)


class SemanService:
    def __init__(self, s3_service, file_manager: SemanReportManager):
        self.s3_service   = s3_service
        self.file_manager = file_manager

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
        FastAPI BackgroundTask — lightweight, returns immediately.

        Flow:
          1. Upload video to S3
          2. Update DB with video URL
          3. Enqueue Celery task for ML inference (worker handles everything else)
        """
        try:
            # 1. Upload to S3
            upload = await self.s3_service.upload_seman_video(
                file_data=video_bytes,
                file_name=filename,
                content_type=content_type,
            )
            video_url = upload.get("url") or upload.get("object_key", "")

            # 2. Persist URL in DB
            await self.file_manager.update(report_id, video_url=video_url)

            # 3. Enqueue to Celery worker (FIFO via Redis)
            logger.info(f"[{report_id}] Enqueueing to Celery: {video_url}")
            from worker import process_video_task as celery_process_task
            celery_process_task.delay(report_id, video_url)

        except Exception as e:
            logger.exception(f"[{report_id}] Failed to enqueue task: {e}")
            try:
                await self.file_manager.update(
                    report_id, status="failed", result_data={"error": str(e)}
                )
            except Exception:
                pass


__all__ = ["SemanService"]
