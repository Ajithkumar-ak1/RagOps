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
from app.repositories.document_repo import DocumentRepository
from app.repositories.job_repo import JobRepository
from app.repositories.project_repo import ProjectRepository
from app.schemas.common import PaginatedResponse
from app.schemas.document import DocumentResponse, DocumentUploadResponse
from app.services.document_service import DocumentService

router = APIRouter(tags=["documents"])


def _service(db: AsyncDatabase[Any], settings: Settings) -> DocumentService:
    return DocumentService(
        project_repo=ProjectRepository(db),
        doc_repo=DocumentRepository(db),
        job_repo=JobRepository(db),
        settings=settings,
    )


@router.post(
    "/projects/{project_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("20/minute", key_func=get_user_or_ip_key)
async def upload_documents(
    request: Request,
    project_id: str,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> DocumentUploadResponse:
    svc = _service(db, settings)
    docs, job_id, doc_ids = await svc.prepare_uploads(current_user.id, project_id, files)
    background_tasks.add_task(
        svc.ingest_documents_job,
        owner_id=current_user.id,
        project_id=project_id,
        document_ids=doc_ids,
        job_id=job_id,
        embedder=embedder,
    )
    return DocumentUploadResponse(documents=docs, job_id=job_id)


@router.get(
    "/projects/{project_id}/documents",
    response_model=PaginatedResponse[DocumentResponse],
)
async def list_documents(
    project_id: str,
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[DocumentResponse]:
    return await _service(db, settings).list_documents(
        current_user.id, project_id, limit=limit, cursor=cursor
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> None:
    await _service(db, settings).delete_document(current_user.id, document_id)


@router.post(
    "/documents/{document_id}/reprocess",
    status_code=status.HTTP_202_ACCEPTED,
)
async def reprocess_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> dict[str, str]:
    svc = _service(db, settings)
    doc = await svc.doc_repo.get_by_id(current_user.id, document_id)
    job_id = await svc.queue_reprocess(current_user.id, document_id)
    assert doc is not None
    background_tasks.add_task(
        svc.ingest_documents_job,
        owner_id=current_user.id,
        project_id=doc["project_id"],
        document_ids=[document_id],
        job_id=job_id,
        embedder=embedder,
    )
    return {"job_id": job_id}
