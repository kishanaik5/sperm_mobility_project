from pydantic import BaseModel
from typing import Optional, Any
from datetime import datetime


class SemanUploadResponse(BaseModel):
    report_id: str
    status: str  # always "processing"


class SemanReportResponse(BaseModel):
    uid: str
    user_id: str
    video_url: str
    status: str          # "processing" | "success" | "failed"
    slide_on: Optional[bool] = None
    zoom_level: Optional[int] = None
    result_data: Optional[dict[str, Any]] = None
    meta_data: Optional[dict[str, Any]] = None
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class SemanReportHistoryResponse(BaseModel):
    reports: list[SemanReportResponse]
