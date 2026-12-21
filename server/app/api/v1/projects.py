from typing import Any

from fastapi import APIRouter, Depends, Query, status
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext, get_app_settings, get_current_user, get_database
from app.core.config import Settings
from app.repositories.document_repo import DocumentRepository
from app.repositories.project_repo import ProjectRepository
from app.schemas.common import PaginatedResponse
from app.schemas.pipeline import PipelineConfig, PipelineVersionResponse
from app.schemas.project import ProjectCreate, ProjectResponse, ProjectUpdate
from app.services.project_service import ProjectService

router = APIRouter(prefix="/projects", tags=["projects"])


def _service(db: AsyncDatabase[Any], settings: Settings) -> ProjectService:
    return ProjectService(ProjectRepository(db), DocumentRepository(db), settings)


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    body: ProjectCreate,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> ProjectResponse:
    return await _service(db, settings).create_project(current_user.id, body.name)


@router.get("", response_model=PaginatedResponse[ProjectResponse])
async def list_projects(
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[ProjectResponse]:
    return await _service(db, settings).list_projects(
        current_user.id, limit=limit, cursor=cursor
    )


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> ProjectResponse:
    return await _service(db, settings).get_project(current_user.id, project_id)


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    body: ProjectUpdate,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> ProjectResponse:
    return await _service(db, settings).update_project(
        current_user.id, project_id, body.name
    )


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> None:
    await _service(db, settings).delete_project(current_user.id, project_id)


@router.get("/{project_id}/pipeline", response_model=PipelineVersionResponse)
async def get_pipeline(
    project_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PipelineVersionResponse:
    return await _service(db, settings).get_pipeline(current_user.id, project_id)


@router.put("/{project_id}/pipeline", response_model=PipelineVersionResponse)
async def update_pipeline(
    project_id: str,
    body: PipelineConfig,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PipelineVersionResponse:
    resp, _chunking_changed = await _service(db, settings).update_pipeline(
        current_user.id, project_id, body
    )
    return resp


@router.get(
    "/{project_id}/pipeline/versions",
    response_model=PaginatedResponse[PipelineVersionResponse],
)
async def list_pipeline_versions(
    project_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[PipelineVersionResponse]:
    return await _service(db, settings).list_pipeline_versions(
        current_user.id, project_id, limit=limit, cursor=cursor
    )
