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
from app.schemas.experiment import (
    ExperimentCreate,
    ExperimentResponse,
    ExperimentRunAccepted,
    ExperimentSweepRequest,
)
from app.services.experiment_service import ExperimentService

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post(
    "",
    response_model=ExperimentRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("5/minute", key_func=get_user_or_ip_key)
async def run_experiment(
    request: Request,
    body: ExperimentCreate,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> ExperimentRunAccepted:
    svc = ExperimentService(db, settings)
    exp, job_id = await svc.prepare_single(current_user.id, body)
    background_tasks.add_task(
        svc.execute_experiments_job,
        user_ctx=current_user,
        project_id=body.project_id,
        experiment_ids=[exp.id],
        job_id=job_id,
        embedder=embedder,
    )
    return ExperimentRunAccepted(experiments=[exp], job_id=job_id)


@router.post(
    "/sweep",
    response_model=ExperimentRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("5/minute", key_func=get_user_or_ip_key)
async def run_sweep(
    request: Request,
    body: ExperimentSweepRequest,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> ExperimentRunAccepted:
    svc = ExperimentService(db, settings)
    exps, job_id = await svc.prepare_sweep(current_user.id, body)
    background_tasks.add_task(
        svc.execute_experiments_job,
        user_ctx=current_user,
        project_id=body.project_id,
        experiment_ids=[e.id for e in exps],
        job_id=job_id,
        embedder=embedder,
    )
    return ExperimentRunAccepted(experiments=exps, job_id=job_id)


@router.get("", response_model=PaginatedResponse[ExperimentResponse])
async def list_experiments(
    project_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[ExperimentResponse]:
    svc = ExperimentService(db, settings)
    return await svc.list_experiments(
        current_user.id, project_id=project_id, limit=limit, cursor=cursor
    )


@router.get("/compare", response_model=list[ExperimentResponse])
async def compare_experiments(
    ids: str = Query(..., min_length=1),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> list[ExperimentResponse]:
    svc = ExperimentService(db, settings)
    return await svc.compare_experiments(current_user.id, ids)


@router.delete("/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_experiment(
    experiment_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> None:
    svc = ExperimentService(db, settings)
    await svc.delete_experiment(current_user.id, experiment_id)
