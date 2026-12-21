from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

JobStatus = Literal["queued", "running", "done", "failed"]


class JobResponse(BaseModel):
    id: str
    type: str
    status: JobStatus
    progress: int = 0
    error: str | None = None
    result_ref: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
