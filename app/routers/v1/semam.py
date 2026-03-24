import json
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
from starlette import status

from config import get_settings, get_engine
from managers.semanManager import SemanReportManager
from models.semanModels import SemanUploadResponse, SemanReportResponse, SemanReportHistoryResponse
from services.s3Service import S3Service
from services.semanService import SemanService

router   = APIRouter()
settings = get_settings()
engine   = get_engine()

# Initialize with SEMEN-isolated S3 credentials
s3_service    = S3Service(
    s3_bucket=settings.semen_s3_public_bucket,
    region_name=settings.semen_region,
    aws_access_key_id=settings.semen_s3_access_key,
    aws_secret_access_key=settings.semen_s3_secret_access_key,
)
seman_manager = SemanReportManager(engine)
seman_service = SemanService(s3_service=s3_service, file_manager=seman_manager)


@router.post("/", response_model=SemanUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_seman_video(
    background_tasks: BackgroundTasks,
    request:    Request,
    video:      Optional[UploadFile] = File(None),
    slide_on:   Optional[str]        = Form(None),
    zoom_level: Optional[str]        = Form(None),
    meta_data:  Optional[str]        = Form(None),
):
    """
    Start a new semen analysis.
    Accepts the video as multipart/form-data.
    Returns report_id immediately with status='processing'.
    Poll GET /{report_id} until status != 'processing'.
    """
    user_id = getattr(request.state, "user_id", "anonymous")

    if not video:
        raise HTTPException(status_code=400, detail="video file is required.")

    meta_dict = None
    if meta_data and meta_data.strip():
        try:
            meta_dict = json.loads(meta_data)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="meta_data must be valid JSON.")

    # Parse empty strings gracefully from form-data clients (like Postman or curl leaving fields blank)
    parsed_slide_on = slide_on.lower() in ("true", "1", "yes", "on") if (slide_on and slide_on.strip()) else None
    
    parsed_zoom_level = None
    if zoom_level and zoom_level.strip():
        try:
            parsed_zoom_level = int(zoom_level)
        except ValueError:
            raise HTTPException(status_code=400, detail="zoom_level must be an integer.")

    video_bytes = await video.read()

    # Create a stub DB record immediately so the caller has an ID to poll
    record = await seman_manager.create(
        user_id=user_id,
        video_url="pending",
        status="processing",
        slide_on=parsed_slide_on,
        zoom_level=parsed_zoom_level,
        meta_data=meta_dict,
    )

    # Enqueue background processing — HTTP response is already on its way
    background_tasks.add_task(
        seman_service.process_video_task,
        report_id=record.uid,
        video_bytes=video_bytes,
        filename=video.filename,
        content_type=video.content_type,
        slide_on=parsed_slide_on,
        zoom_level=parsed_zoom_level,
        meta_data=meta_dict,
        user_id=user_id,
    )

    return SemanUploadResponse(report_id=record.uid, status="processing")


@router.get("/history", response_model=SemanReportHistoryResponse)
async def get_seman_history(request: Request):
    """Return all reports for the current user, newest first."""
    user_id = getattr(request.state, "user_id", "anonymous")
    reports = await seman_manager.get_all(user_id=user_id)
    return SemanReportHistoryResponse(reports=reports)


@router.get("/{report_id}", response_model=SemanReportResponse)
async def get_seman_report(report_id: str):
    """Poll for the result of a specific report."""
    record = await seman_manager.get(id=report_id)
    if not record:
        raise HTTPException(status_code=404, detail="Report not found.")
    return record
