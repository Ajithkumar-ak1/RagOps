import asyncio
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.db import gridfs as gridfs_storage
from app.rag.bm25_index import bm25_manager
from app.repositories.document_repo import DocumentRepository
from app.repositories.project_repo import ProjectRepository
from app.schemas.common import PaginatedResponse
from app.schemas.pipeline import PipelineConfig, PipelineVersionResponse, resolve_pipeline_config
from app.schemas.project import ProjectResponse


class ProjectService:
    def __init__(
        self,
        project_repo: ProjectRepository,
        doc_repo: DocumentRepository,
        settings: Settings,
    ) -> None:
        self.project_repo = project_repo
        self.doc_repo = doc_repo
        self.settings = settings

    async def _to_response(
        self, proj: dict[str, Any], pipe: dict[str, Any] | None = None
    ) -> ProjectResponse:
        pid = str(proj["_id"])
        owner_id = proj["owner_id"]
        if pipe is None:
            pipe = await self.project_repo.get_current_pipeline(owner_id, pid)
        cfg = resolve_pipeline_config(
            PipelineConfig(**(pipe["config"] if pipe else {})), self.settings
        )
        total_docs, ready_docs, processing_docs = await self.project_repo.get_doc_counts(
            owner_id, pid
        )
        return ProjectResponse(
            id=pid,
            name=proj["name"],
            current_pipeline_version=int(proj.get("current_pipeline_version", 1)),
            pipeline=cfg,
            doc_count=total_docs,
            ready_doc_count=ready_docs,
            processing_doc_count=processing_docs,
            created_at=proj["created_at"],
            updated_at=proj["updated_at"],
        )

    async def create_project(self, owner_id: str, name: str) -> ProjectResponse:
        proj, pipe = await self.project_repo.create(
            owner_id, name, default_model=self.settings.groq_model
        )
        return await self._to_response(proj, pipe)

    async def list_projects(
        self, owner_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> PaginatedResponse[ProjectResponse]:
        rows, next_cursor, total = await self.project_repo.list_by_owner(
            owner_id, limit=limit, cursor=cursor
        )
        items = [await self._to_response(r) for r in rows]
        return PaginatedResponse(items=items, next_cursor=next_cursor, total=total)

    async def get_project(self, owner_id: str, project_id: str) -> ProjectResponse:
        proj = await self.project_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        return await self._to_response(proj)

    async def update_project(
        self, owner_id: str, project_id: str, name: str
    ) -> ProjectResponse:
        proj = await self.project_repo.update_name(owner_id, project_id, name)
        if proj is None:
            raise NotFoundError("Project not found")
        return await self._to_response(proj)

    async def delete_project(self, owner_id: str, project_id: str) -> None:
        file_refs = await self.project_repo.delete_with_cascade(owner_id, project_id)
        if file_refs is None:
            raise NotFoundError("Project not found")
        upload_dir = Path(self.settings.upload_dir)
        for ref in file_refs:
            if ref.get("gridfs_id"):
                await gridfs_storage.delete_file(
                    self.project_repo.db, ref["gridfs_id"]
                )
            if ref.get("stored_name"):
                file_path = upload_dir / ref["stored_name"]
                await asyncio.to_thread(file_path.unlink, True)
        bm25_manager.invalidate(project_id)

    async def get_pipeline(self, owner_id: str, project_id: str) -> PipelineVersionResponse:
        proj = await self.project_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        pipe = await self.project_repo.get_current_pipeline(owner_id, project_id)
        if pipe is None:
            raise NotFoundError("Pipeline not found")
        return PipelineVersionResponse(
            id=str(pipe["_id"]),
            project_id=project_id,
            version=int(pipe["version"]),
            config=resolve_pipeline_config(PipelineConfig(**pipe["config"]), self.settings),
            created_at=pipe["created_at"],
        )

    async def update_pipeline(
        self, owner_id: str, project_id: str, new_config: PipelineConfig
    ) -> tuple[PipelineVersionResponse, bool]:
        proj = await self.project_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        prev_pipe = await self.project_repo.get_current_pipeline(owner_id, project_id)
        prev_cfg = PipelineConfig(**prev_pipe["config"]) if prev_pipe else PipelineConfig()

        chunking_changed = (
            prev_cfg.chunk_strategy != new_config.chunk_strategy
            or prev_cfg.chunk_size != new_config.chunk_size
            or prev_cfg.chunk_overlap != new_config.chunk_overlap
        )

        created = await self.project_repo.create_pipeline_version(
            owner_id, project_id, new_config
        )
        if created is None:
            raise NotFoundError("Project not found")

        if chunking_changed:
            await self.doc_repo.mark_project_docs_queued(owner_id, project_id)

        resp = PipelineVersionResponse(
            id=str(created["_id"]),
            project_id=project_id,
            version=int(created["version"]),
            config=PipelineConfig(**created["config"]),
            created_at=created["created_at"],
        )
        return resp, chunking_changed

    async def list_pipeline_versions(
        self, owner_id: str, project_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> PaginatedResponse[PipelineVersionResponse]:
        proj = await self.project_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        rows, next_cursor, total = await self.project_repo.list_pipeline_versions(
            owner_id, project_id, limit=limit, cursor=cursor
        )
        items = [
            PipelineVersionResponse(
                id=str(r["_id"]),
                project_id=project_id,
                version=int(r["version"]),
                config=PipelineConfig(**r["config"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]
        return PaginatedResponse(items=items, next_cursor=next_cursor, total=total)
