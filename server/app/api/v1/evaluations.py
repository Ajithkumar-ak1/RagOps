from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Request, UploadFile, status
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
from app.schemas.evaluation import (
    DatasetCreate,
    DatasetGenerateRequest,
    DatasetResponse,
    DatasetUpdate,
    EvaluationEstimateRequest,
    EvaluationEstimateResponse,
    EvaluationRunAccepted,
    EvaluationRunRequest,
    EvaluationRunResponse,
)
from app.services.evaluation_service import EvaluationService

router = APIRouter(tags=["evaluations"])


@router.post("/datasets", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
async def create_dataset(
    body: DatasetCreate,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> DatasetResponse:
    return await EvaluationService(db, settings).create_dataset(current_user.id, body)


@router.get("/datasets", response_model=PaginatedResponse[DatasetResponse])
async def list_datasets(
    project_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[DatasetResponse]:
    return await EvaluationService(db, settings).list_datasets(
        current_user.id, project_id=project_id, limit=limit, cursor=cursor
    )


@router.post(
    "/datasets/generate",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def generate_dataset(
    body: DatasetGenerateRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> DatasetResponse:
    return await EvaluationService(db, settings).generate_dataset(current_user.id, body)


@router.post(
    "/datasets/upload",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    project_id: str = Query(...),
    name: str = Query(..., min_length=1, max_length=120),
    file: UploadFile = File(...),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> DatasetResponse:
    return await EvaluationService(db, settings).upload_dataset(
        current_user.id, project_id=project_id, name=name, file=file
    )


@router.patch("/datasets/{dataset_id}", response_model=DatasetResponse)
async def update_dataset(
    dataset_id: str,
    body: DatasetUpdate,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> DatasetResponse:
    return await EvaluationService(db, settings).update_dataset(current_user.id, dataset_id, body)


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(
    dataset_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> None:
    await EvaluationService(db, settings).delete_dataset(current_user.id, dataset_id)


@router.post("/evaluations/estimate", response_model=EvaluationEstimateResponse)
async def estimate_evaluation(
    body: EvaluationEstimateRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> EvaluationEstimateResponse:
    return await EvaluationService(db, settings).estimate_cost(current_user.id, body)


@router.post(
    "/evaluations/run",
    response_model=EvaluationRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("5/minute", key_func=get_user_or_ip_key)
async def run_evaluation(
    request: Request,
    body: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> EvaluationRunAccepted:
    svc = EvaluationService(db, settings)
    ev, job_id, test_cases = await svc.prepare_run(
        current_user.id,
        body.project_id,
        body.dataset_id,
        auto_generate=body.auto_generate,
        pipeline_version=body.pipeline_version,
        sample_size=body.sample_size,
        categories=body.categories,
        metrics=list(body.metrics) if body.metrics else None,
        include_rule_faithfulness=body.include_rule_faithfulness,
    )
    background_tasks.add_task(
        svc.execute_evaluation_job,
        user_ctx=current_user,
        project_id=body.project_id,
        evaluation_id=ev.id,
        test_cases=test_cases,
        job_id=job_id,
        embedder=embedder,
    )
    return EvaluationRunAccepted(evaluation=ev, job_id=job_id)


@router.post(
    "/evaluations/{evaluation_id}/resume",
    response_model=EvaluationRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_evaluation(
    evaluation_id: str,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> EvaluationRunAccepted:
    svc = EvaluationService(db, settings)
    ev, job_id, remaining = await svc.prepare_resume(current_user.id, evaluation_id)
    background_tasks.add_task(
        svc.execute_evaluation_job,
        user_ctx=current_user,
        project_id=ev.project_id,
        evaluation_id=ev.id,
        test_cases=remaining,
        job_id=job_id,
        embedder=embedder,
        resume=True,
    )
    return EvaluationRunAccepted(evaluation=ev, job_id=job_id)


@router.post(
    "/evaluations/{evaluation_id}/retry-incomplete",
    response_model=EvaluationRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_incomplete_evaluation(
    evaluation_id: str,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> EvaluationRunAccepted:
    svc = EvaluationService(db, settings)
    ev, job_id, to_retry = await svc.prepare_retry_incomplete(current_user.id, evaluation_id)
    background_tasks.add_task(
        svc.execute_evaluation_job,
        user_ctx=current_user,
        project_id=ev.project_id,
        evaluation_id=ev.id,
        test_cases=to_retry,
        job_id=job_id,
        embedder=embedder,
        resume=True,
    )
    return EvaluationRunAccepted(evaluation=ev, job_id=job_id)


@router.post("/evaluations/{evaluation_id}/cancel", response_model=EvaluationRunResponse)
async def cancel_evaluation(
    evaluation_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> EvaluationRunResponse:
    return await EvaluationService(db, settings).cancel_run(current_user.id, evaluation_id)


@router.get("/evaluations", response_model=PaginatedResponse[EvaluationRunResponse])
async def list_evaluations(
    project_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[EvaluationRunResponse]:
    return await EvaluationService(db, settings).list_runs(
        current_user.id, project_id=project_id, limit=limit, cursor=cursor
    )


@router.get("/evaluations/{evaluation_id}", response_model=EvaluationRunResponse)
async def get_evaluation(
    evaluation_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> EvaluationRunResponse:
    return await EvaluationService(db, settings).get_run(current_user.id, evaluation_id)


@router.post("/evaluations/{evaluation_id}/baseline", response_model=EvaluationRunResponse)
async def set_baseline(
    evaluation_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> EvaluationRunResponse:
    return await EvaluationService(db, settings).set_baseline(current_user.id, evaluation_id)


@router.delete("/evaluations/{evaluation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_evaluation(
    evaluation_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> None:
    await EvaluationService(db, settings).delete_run(current_user.id, evaluation_id)
