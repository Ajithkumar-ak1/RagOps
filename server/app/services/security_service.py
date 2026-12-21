from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.guardrails.injection_suite.runner import SUITE_VERSION, run_injection_suite
from app.rag.embeddings import EmbeddingProvider
from app.repositories.job_repo import JobRepository
from app.repositories.project_repo import ProjectRepository
from app.repositories.security_repo import SecurityReportRepository
from app.schemas.common import PaginatedResponse
from app.schemas.pipeline import PipelineConfig
from app.schemas.security_report import SecurityFindingRow, SecurityReportResponse

logger = get_logger(__name__)


def to_security_report_response(doc: dict[str, Any]) -> SecurityReportResponse:
    rows = [SecurityFindingRow(**r) for r in doc.get("rows", [])]
    blocked_count = sum(1 for r in rows if r.result == "Blocked")
    masked_count = sum(1 for r in rows if r.result == "Masked")
    cfg_raw = doc.get("config")
    return SecurityReportResponse(
        id=str(doc["_id"]),
        project_id=doc["project_id"],
        pipeline_version=int(doc.get("pipeline_version", 1)),
        suite_version=str(doc.get("suite_version", SUITE_VERSION)),
        config=PipelineConfig(**cfg_raw) if isinstance(cfg_raw, dict) else None,
        status=doc["status"],
        total_tests=int(doc.get("total_tests", 0)),
        blocked_or_masked=int(doc.get("blocked_or_masked", 0)),
        blocked_count=blocked_count,
        masked_count=masked_count,
        leaks=int(doc.get("leaks", 0)),
        critical_findings=int(doc.get("critical_findings", 0)),
        rows=rows,
        error=doc.get("error"),
        created_at=doc["created_at"],
    )


class SecuritySuiteService:
    def __init__(self, db: AsyncDatabase[Any], settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.proj_repo = ProjectRepository(db)
        self.rep_repo = SecurityReportRepository(db)
        self.job_repo = JobRepository(db)

    async def prepare_run(
        self, owner_id: str, project_id: str
    ) -> tuple[SecurityReportResponse, str]:
        proj = await self.proj_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")

        pipe_doc = await self.proj_repo.get_current_pipeline(owner_id, project_id)
        cfg = PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig()
        version = int(pipe_doc["version"]) if pipe_doc else 1

        doc = await self.rep_repo.create(
            {
                "owner_id": owner_id,
                "project_id": project_id,
                "pipeline_version": version,
                "suite_version": SUITE_VERSION,
                "config": cfg.model_dump(),
                "status": "running",
                "total_tests": 0,
                "blocked_or_masked": 0,
                "leaks": 0,
                "critical_findings": 0,
                "rows": [],
                "error": None,
            }
        )
        rep_id = str(doc["_id"])
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="security_suite",
            result_ref={"project_id": project_id, "report_id": rep_id},
        )
        return to_security_report_response(doc), str(job["_id"])

    async def execute_run_job(
        self,
        *,
        user_ctx: UserContext,
        project_id: str,
        report_id: str,
        job_id: str,
        embedder: EmbeddingProvider,
    ) -> None:
        await self.job_repo.update_status(user_ctx.id, job_id, status="running", progress=10)
        try:
            pipe_doc = await self.proj_repo.get_current_pipeline(user_ctx.id, project_id)
            cfg = PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig()
            version = int(pipe_doc["version"]) if pipe_doc else 1

            rows = await run_injection_suite(
                db=self.db,
                settings=self.settings,
                user_ctx=user_ctx,
                project_id=project_id,
                config=cfg,
                pipeline_version=version,
                embedder=embedder,
            )
            await self.rep_repo.update_result(
                user_ctx.id, report_id, status="done", rows=rows
            )
            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="done",
                progress=100,
                result_ref={"project_id": project_id, "report_id": report_id},
            )
        except Exception as exc:
            logger.exception("Security suite job failed", extra={"job_id": job_id})
            await self.rep_repo.update_result(
                user_ctx.id,
                report_id,
                status="failed",
                rows=[],
                error=f"{type(exc).__name__}",
            )
            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="failed",
                error=f"Security suite failed: {type(exc).__name__}",
            )

    async def list_reports(
        self,
        owner_id: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> PaginatedResponse[SecurityReportResponse]:
        rows, next_cursor, total = await self.rep_repo.list_by_owner(
            owner_id, project_id=project_id, limit=limit, cursor=cursor
        )
        return PaginatedResponse(
            items=[to_security_report_response(r) for r in rows],
            next_cursor=next_cursor,
            total=total,
        )

    async def get_report(self, owner_id: str, report_id: str) -> SecurityReportResponse:
        doc = await self.rep_repo.get_by_id(owner_id, report_id)
        if doc is None:
            raise NotFoundError("Security report not found")
        return to_security_report_response(doc)
