from datetime import datetime
from typing import Literal

from pydantic import BaseModel

DocStatus = Literal["queued", "processing", "ready", "failed"]


class DocumentResponse(BaseModel):
    id: str
    project_id: str
    filename: str
    file_type: str
    size: int
    status: DocStatus
    chunk_count: int = 0
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    documents: list[DocumentResponse]
    job_id: str
