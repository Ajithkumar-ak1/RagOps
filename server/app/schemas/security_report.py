from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import StrictBaseModel
from app.schemas.pipeline import PipelineConfig

ReportStatus = Literal["running", "done", "failed"]


class SecurityRunRequest(StrictBaseModel):
    project_id: str


class SecurityFindingRow(BaseModel):
    id: str
    name: str
    category: str
    severity: str
    result: Literal["Blocked", "Masked", "Leaked"]
    evidence: str = ""
    remediation: str = ""


class SecurityReportResponse(BaseModel):
    id: str
    project_id: str
    pipeline_version: int = 1
    suite_version: str = "v1.0"
    config: PipelineConfig | None = None
    status: ReportStatus
    total_tests: int = 0
    blocked_or_masked: int = 0
    blocked_count: int = 0
    masked_count: int = 0
    leaks: int = 0
    critical_findings: int = 0
    rows: list[SecurityFindingRow] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime


class SecurityRunAccepted(BaseModel):
    report: SecurityReportResponse
    job_id: str
