import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import (
    UserContext,
    get_app_settings,
    get_current_user,
    get_database,
    get_embedding_provider,
    get_project_repo,
)
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.rate_limit import get_user_or_ip_key, limiter
from app.rag.embeddings import EmbeddingProvider
from app.rag.pipeline import RAGPipeline
from app.repositories.project_repo import ProjectRepository
from app.schemas.pipeline import PipelineConfig
from app.schemas.trace import CitationSchema, QueryRequest, QueryResponse

router = APIRouter(tags=["query"])


@router.post("/projects/{project_id}/query", response_model=QueryResponse)
@limiter.limit("30/minute", key_func=get_user_or_ip_key)
async def query_project(
    request: Request,
    project_id: str,
    body: QueryRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
    proj_repo: ProjectRepository = Depends(get_project_repo),
) -> QueryResponse:
    proj = await proj_repo.get_by_id(current_user.id, project_id)
    if proj is None:
        raise NotFoundError("Project not found")

    if body.pipeline_version is not None:
        pipe_doc = await proj_repo.get_pipeline_version(
            current_user.id, project_id, body.pipeline_version
        )
        if pipe_doc is None:
            raise NotFoundError(f"Pipeline version {body.pipeline_version} not found")
    else:
        pipe_doc = await proj_repo.get_current_pipeline(current_user.id, project_id)
    cfg = PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig()
    version = int(pipe_doc["version"]) if pipe_doc else 1

    rag = RAGPipeline(db, settings)
    res = await rag.run(
        config=cfg,
        pipeline_version=version,
        project_id=project_id,
        question=body.question,
        user_ctx=current_user,
        project_name=str(proj.get("name", "")) or None,
        embedder=embedder,
        save_trace=True,
        interactive=True,
    )
    return QueryResponse(
        answer=res.answer,
        citations=[CitationSchema(**c) for c in res.citations],
        trace_id=res.trace_id,
        provider=res.provider,
        latency_ms=res.latency_ms,
        status=res.status,
    )


@router.post("/projects/{project_id}/query/stream")
@limiter.limit("30/minute", key_func=get_user_or_ip_key)
async def query_project_stream(
    request: Request,
    project_id: str,
    body: QueryRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
    proj_repo: ProjectRepository = Depends(get_project_repo),
) -> StreamingResponse:
    proj = await proj_repo.get_by_id(current_user.id, project_id)
    if proj is None:
        raise NotFoundError("Project not found")

    if body.pipeline_version is not None:
        pipe_doc = await proj_repo.get_pipeline_version(
            current_user.id, project_id, body.pipeline_version
        )
        if pipe_doc is None:
            raise NotFoundError(f"Pipeline version {body.pipeline_version} not found")
    else:
        pipe_doc = await proj_repo.get_current_pipeline(current_user.id, project_id)
    cfg = PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig()
    version = int(pipe_doc["version"]) if pipe_doc else 1
    rag = RAGPipeline(db, settings)

    async def _event_gen() -> AsyncIterator[str]:
        async for evt in rag.run_stream(
            config=cfg,
            pipeline_version=version,
            project_id=project_id,
            question=body.question,
            user_ctx=current_user,
            project_name=str(proj.get("name", "")) or None,
            embedder=embedder,
            save_trace=True,
            interactive=True,
        ):
            yield f"data: {json.dumps(evt)}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
