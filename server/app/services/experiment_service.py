import asyncio
import time
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext
from app.core.config import Settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.core.logging import get_logger
from app.core.security import decrypt_user_provider_keys
from app.evaluation.ragas_runner import RagasEvaluator
from app.rag.embeddings import EmbeddingProvider
from app.rag.pipeline import RAGPipeline
from app.repositories.evaluation_repo import EvaluationRepository
from app.repositories.experiment_repo import ExperimentRepository
from app.repositories.job_repo import JobRepository
from app.repositories.project_repo import ProjectRepository
from app.repositories.user_repo import UserRepository
from app.schemas.common import PaginatedResponse
from app.schemas.experiment import (
    ExperimentCreate,
    ExperimentResponse,
    ExperimentSweepRequest,
)
from app.schemas.pipeline import PipelineConfig, resolve_pipeline_config

logger = get_logger(__name__)

_DEFAULT_PROBE_QUESTIONS = [
    "What is the main policy described in the documents?",
    "What are the key timelines or limits mentioned?",
    "Who is responsible for approvals or exceptions?",
]


def to_experiment_response(doc: dict[str, Any]) -> ExperimentResponse:
    return ExperimentResponse(
        id=str(doc["_id"]),
        project_id=doc["project_id"],
        name=doc["name"],
        pipeline_version=int(doc.get("pipeline_version", 1)),
        config=PipelineConfig(**doc["config"]),
        dataset_id=doc.get("dataset_id"),
        dataset_name=doc.get("dataset_name"),
        faithfulness=float(doc.get("faithfulness", 0.0)),
        answer_relevancy=float(doc.get("answer_relevancy", 0.0)),
        context_recall=float(doc.get("context_recall", 0.0)),
        avg_latency_ms=int(doc.get("avg_latency_ms", 0)),
        avg_tokens=int(doc.get("avg_tokens", 0)),
        status=doc["status"],
        progress_done=int(doc.get("progress_done", 0)),
        progress_total=int(doc.get("progress_total", 0)),
        current_step=doc.get("current_step"),
        error=doc.get("error"),
        created_at=doc["created_at"],
    )


class ExperimentService:
    def __init__(self, db: AsyncDatabase[Any], settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.proj_repo = ProjectRepository(db)
        self.exp_repo = ExperimentRepository(db)
        self.job_repo = JobRepository(db)

    async def _resolve_dataset(
        self, owner_id: str, project_id: str, dataset_id: str | None
    ) -> tuple[str | None, str]:
        eval_repo = EvaluationRepository(self.db)
        if dataset_id:
            ds = await eval_repo.get_dataset(owner_id, dataset_id)
            if ds is None:
                raise NotFoundError("Dataset not found")
            return str(ds["_id"]), str(ds.get("name") or "Dataset")
        latest = await eval_repo.get_latest_dataset_for_project(owner_id, project_id)
        if latest is not None:
            return str(latest["_id"]), str(latest.get("name") or "Dataset")
        return None, "Default probe questions"

    async def prepare_single(
        self, owner_id: str, body: ExperimentCreate
    ) -> tuple[ExperimentResponse, str]:
        proj = await self.proj_repo.get_by_id(owner_id, body.project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        pipe_doc = await self.proj_repo.get_current_pipeline(owner_id, body.project_id)
        version = int(pipe_doc["version"]) if pipe_doc else 1
        cfg = resolve_pipeline_config(
            body.config
            or (PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig()),
            self.settings,
        )
        name = body.name or f"{cfg.retrieval_mode}-{cfg.chunk_size}-k{cfg.top_k}"
        ds_id, ds_name = await self._resolve_dataset(owner_id, body.project_id, body.dataset_id)

        exp_doc = await self.exp_repo.create(
            {
                "owner_id": owner_id,
                "project_id": body.project_id,
                "name": name,
                "pipeline_version": version,
                "config": cfg.model_dump(),
                "dataset_id": ds_id,
                "dataset_name": ds_name,
                "status": "running",
                "progress_done": 0,
                "progress_total": 0,
                "current_step": "Queued",
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "avg_latency_ms": 0,
                "avg_tokens": 0,
                "error": None,
            }
        )
        exp_id = str(exp_doc["_id"])
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="experiment",
            result_ref={"project_id": body.project_id, "experiment_ids": [exp_id]},
        )
        return to_experiment_response(exp_doc), str(job["_id"])

    async def prepare_sweep(
        self, owner_id: str, body: ExperimentSweepRequest
    ) -> tuple[list[ExperimentResponse], str]:
        proj = await self.proj_repo.get_by_id(owner_id, body.project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        pipe_doc = await self.proj_repo.get_current_pipeline(owner_id, body.project_id)
        version = int(pipe_doc["version"]) if pipe_doc else 1
        base_cfg = resolve_pipeline_config(
            PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig(),
            self.settings,
        )
        ds_id, ds_name = await self._resolve_dataset(owner_id, body.project_id, body.dataset_id)

        created_docs: list[dict[str, Any]] = []
        for mode in body.retrieval_modes:
            for cs in body.chunk_sizes:
                for tk in body.top_ks:
                    overlap = min(base_cfg.chunk_overlap, cs - 1)
                    cfg = base_cfg.model_copy(
                        update={
                            "retrieval_mode": mode,
                            "chunk_size": cs,
                            "chunk_overlap": overlap,
                            "top_k": tk,
                        }
                    )
                    doc = await self.exp_repo.create(
                        {
                            "owner_id": owner_id,
                            "project_id": body.project_id,
                            "name": f"{mode}-{cs}-k{tk}",
                            "pipeline_version": version,
                            "config": cfg.model_dump(),
                            "dataset_id": ds_id,
                            "dataset_name": ds_name,
                            "status": "running",
                            "faithfulness": 0.0,
                            "answer_relevancy": 0.0,
                            "context_recall": 0.0,
                            "avg_latency_ms": 0,
                            "avg_tokens": 0,
                            "error": None,
                        }
                    )
                    created_docs.append(doc)

        exp_ids = [str(d["_id"]) for d in created_docs]
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="experiment_sweep",
            result_ref={"project_id": body.project_id, "experiment_ids": exp_ids},
        )
        return [to_experiment_response(d) for d in created_docs], str(job["_id"])

    async def execute_experiments_job(
        self,
        *,
        user_ctx: UserContext,
        project_id: str,
        experiment_ids: list[str],
        job_id: str,
        embedder: EmbeddingProvider,
    ) -> None:
        await self.job_repo.update_status(user_ctx.id, job_id, status="running", progress=5)
        try:
            eval_repo = EvaluationRepository(self.db)
            default_dataset_doc = await eval_repo.get_latest_dataset_for_project(
                user_ctx.id, project_id
            )
            default_cases: list[dict[str, Any]] = (
                list(default_dataset_doc.get("test_cases", []))[:4]
                if default_dataset_doc and default_dataset_doc.get("test_cases")
                else [{"question": q, "reference_answer": None} for q in _DEFAULT_PROBE_QUESTIONS]
            )

            user_settings = await UserRepository(self.db).get_user_settings(user_ctx.id)
            user_groq_key, user_gemini_key = decrypt_user_provider_keys(
                user_settings, self.settings.fernet_key
            )

            rag = RAGPipeline(self.db, self.settings)
            evaluator = RagasEvaluator(
                self.db,
                self.settings,
                user_groq_key=user_groq_key,
                user_gemini_key=user_gemini_key,
            )

            total = max(len(experiment_ids), 1)
            exps = await self.exp_repo.get_many_by_ids(user_ctx.id, experiment_ids)
            exp_map = {str(e["_id"]): e for e in exps}

            for idx, exp_id in enumerate(experiment_ids):
                exp_doc = exp_map.get(exp_id)
                if exp_doc is None:
                    continue
                try:
                    test_cases = default_cases
                    if exp_doc.get("dataset_id"):
                        ds_doc = await eval_repo.get_dataset(user_ctx.id, str(exp_doc["dataset_id"]))
                        if ds_doc and ds_doc.get("test_cases"):
                            test_cases = list(ds_doc["test_cases"])[:4]
                    cfg = PipelineConfig(**exp_doc["config"])
                    ver = int(exp_doc.get("pipeline_version", 1))
                    faiths: list[float] = []
                    rels: list[float] = []
                    recs: list[float] = []
                    lats: list[int] = []
                    toks: list[int] = []

                    total_q = len(test_cases)
                    q_timeout = self.settings.eval_question_timeout_seconds
                    logger.info(
                        "Experiment run started",
                        extra={
                            "exp_id": exp_id,
                            "exp_name": exp_doc.get("name"),
                            "mode": cfg.retrieval_mode,
                            "chunk_size": cfg.chunk_size,
                            "top_k": cfg.top_k,
                            "model": cfg.model,
                            "questions": total_q,
                        },
                    )
                    for q_idx, case in enumerate(test_cases):
                        t_q = time.perf_counter()
                        await self.exp_repo.update_progress(
                            user_ctx.id,
                            exp_id,
                            progress_done=q_idx,
                            progress_total=total_q,
                            current_step=f"Q{q_idx + 1}/{total_q}: Retrieving & generating answer…",
                        )

                        async def _run_case(
                            case: dict[str, Any] = case,
                            q_idx: int = q_idx,
                            exp_id: str = exp_id,
                            cfg: PipelineConfig = cfg,
                            ver: int = ver,
                            total_q: int = total_q,
                        ) -> tuple[Any, Any]:
                            res = await rag.run(
                                config=cfg,
                                pipeline_version=ver,
                                project_id=project_id,
                                question=str(case["question"]),
                                user_ctx=user_ctx,
                                embedder=embedder,
                                save_trace=False,
                            )
                            await self.exp_repo.update_progress(
                                user_ctx.id,
                                exp_id,
                                progress_done=q_idx,
                                progress_total=total_q,
                                current_step=f"Q{q_idx + 1}/{total_q}: Scoring faithfulness & relevancy…",
                            )
                            scores = await evaluator.score_case(
                                question=str(case["question"]),
                                answer=res.answer,
                                contexts=[c.content for c in res.retrieved_chunks],
                                reference=case.get("reference_answer"),
                            )
                            return res, scores

                        res, scores = await asyncio.wait_for(_run_case(), timeout=q_timeout)
                        logger.info(
                            "Experiment question finished",
                            extra={
                                "exp_id": exp_id,
                                "question_idx": f"{q_idx + 1}/{total_q}",
                                "elapsed_s": round(time.perf_counter() - t_q, 2),
                                "faithfulness": scores.faithfulness,
                                "relevancy": scores.answer_relevancy,
                            },
                        )
                        faiths.append(float(scores.faithfulness or 0.0))
                        rels.append(float(scores.answer_relevancy or 0.0))
                        recs.append(float(scores.context_recall or 0.0))
                        lats.append(res.latency_ms)
                        toks.append(res.total_tokens)

                    n = max(len(test_cases), 1)
                    await self.exp_repo.update_result(
                        user_ctx.id,
                        exp_id,
                        status="done",
                        faithfulness=round(sum(faiths) / n, 4),
                        answer_relevancy=round(sum(rels) / n, 4),
                        context_recall=round(sum(recs) / n, 4),
                        avg_latency_ms=int(sum(lats) / n),
                        avg_tokens=int(sum(toks) / n),
                        progress_done=total_q,
                        progress_total=total_q,
                        current_step="Completed",
                    )
                    logger.info(
                        "Experiment run completed",
                        extra={"exp_id": exp_id, "exp_name": exp_doc.get("name")},
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    logger.warning(
                        "Experiment run failed",
                        extra={"exp_id": exp_id, "error": err_msg[:240]},
                    )
                    await self.exp_repo.update_result(
                        user_ctx.id,
                        exp_id,
                        status="failed",
                        current_step="Failed",
                        error=err_msg[:240],
                    )
                await self.job_repo.update_status(
                    user_ctx.id,
                    job_id,
                    status="running",
                    progress=int(((idx + 1) / total) * 95),
                )

            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="done",
                progress=100,
                result_ref={"project_id": project_id, "experiment_ids": experiment_ids},
            )
        except Exception as exc:
            logger.exception("Experiment job failed", extra={"job_id": job_id})
            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="failed",
                error=f"Experiment job failed: {type(exc).__name__}",
            )

    async def list_experiments(
        self,
        owner_id: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> PaginatedResponse[ExperimentResponse]:
        rows, next_cursor, total = await self.exp_repo.list_by_owner(
            owner_id, project_id=project_id, limit=limit, cursor=cursor
        )
        return PaginatedResponse(
            items=[to_experiment_response(r) for r in rows],
            next_cursor=next_cursor,
            total=total,
        )

    async def compare_experiments(
        self, owner_id: str, ids_csv: str
    ) -> list[ExperimentResponse]:
        ids = [i.strip() for i in ids_csv.split(",") if i.strip()]
        if not ids:
            raise BadRequestError("Provide at least one experiment id in ids")
        rows = await self.exp_repo.get_many_by_ids(owner_id, ids)
        return [to_experiment_response(r) for r in rows]

    async def delete_experiment(self, owner_id: str, experiment_id: str) -> None:
        deleted = await self.exp_repo.delete_by_id(owner_id, experiment_id)
        if not deleted:
            raise NotFoundError("Experiment not found")
