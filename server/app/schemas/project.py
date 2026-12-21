from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.common import StrictBaseModel
from app.schemas.pipeline import PipelineConfig


class ProjectCreate(StrictBaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class ProjectUpdate(StrictBaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class ProjectResponse(BaseModel):
    id: str
    name: str
    current_pipeline_version: int
    pipeline: PipelineConfig
    doc_count: int = 0
    ready_doc_count: int = 0
    processing_doc_count: int = 0
    created_at: datetime
    updated_at: datetime
