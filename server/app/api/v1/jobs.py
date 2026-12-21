from typing import Any

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext, get_current_user, get_database
from app.core.exceptions import NotFoundError
from app.repositories.job_repo import JobRepository
from app.schemas.job import JobResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
) -> JobResponse:
    repo = JobRepository(db)
    doc = await repo.get_by_id(current_user.id, job_id)
    if doc is None:
        raise NotFoundError("Job not found")
    return JobResponse(
        id=str(doc["_id"]),
        type=doc["type"],
        status=doc["status"],
        progress=int(doc.get("progress", 0)),
        error=doc.get("error"),
        result_ref=doc.get("result_ref"),
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
    )
