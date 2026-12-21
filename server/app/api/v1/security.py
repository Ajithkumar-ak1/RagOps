from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request, status
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import (
    UserContext,
    get_app_settings,
    get_current_user,
    get_database,
    get_embedding_provider,
)
from app.core.config import Settings
from app.core.rate_limit import get_user_or_ip_key, limiter
from app.rag.embeddings import EmbeddingProvider
from app.schemas.common import PaginatedResponse
from app.schemas.security_report import (
    SecurityReportResponse,
    SecurityRunAccepted,
    SecurityRunRequest,
)
from app.services.security_service import SecuritySuiteService

router = APIRouter(prefix="/security", tags=["security"])


@router.post(
    "/run",
    response_model=SecurityRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("5/minute", key_func=get_user_or_ip_key)
async def run_security_suite(
    request: Request,
    body: SecurityRunRequest,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> SecurityRunAccepted:
    svc = SecuritySuiteService(db, settings)
    report, job_id = await svc.prepare_run(current_user.id, body.project_id)
    background_tasks.add_task(
        svc.execute_run_job,
        user_ctx=current_user,
        project_id=body.project_id,
        report_id=report.id,
        job_id=job_id,
        embedder=embedder,
    )
    return SecurityRunAccepted(report=report, job_id=job_id)


@router.get("/reports", response_model=PaginatedResponse[SecurityReportResponse])
async def list_reports(
    project_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[SecurityReportResponse]:
    svc = SecuritySuiteService(db, settings)
    return await svc.list_reports(
        current_user.id, project_id=project_id, limit=limit, cursor=cursor
    )


@router.get("/reports/{report_id}", response_model=SecurityReportResponse)
async def get_report(
    report_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> SecurityReportResponse:
    svc = SecuritySuiteService(db, settings)
    return await svc.get_report(current_user.id, report_id)
