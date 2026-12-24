import asyncio
import csv
import io
import json
import random
from datetime import UTC, datetime
from typing import Any

from fastapi import UploadFile
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext
from app.core.config import Settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.core.logging import get_logger
from app.core.security import decrypt_user_provider_keys
from app.evaluation.behavior_checks import (
    RULE_BEHAVIORS_NO_KEY_FACTS,
    compute_key_fact_recall,
    evaluate_answer_row_pass,
    evaluate_expected_behavior,
    is_hard_negative_row,
)
from app.evaluation.dataset import generate_qa_from_chunks
from app.evaluation.ragas_runner import (
    DEFAULT_RAGAS_METRICS,
    RagasEvaluator,
    _extract_llm_provider_error,
    estimate_calls_per_question,
    estimate_judge_calls_for_metrics,
)
from app.evaluation.retrieval_metrics import (
    RetrievalCaseMetrics,
    aggregate_retrieval_metrics,
    compute_case_retrieval_metrics,
)
from app.guardrails.citations import (
    filter_citations_by_support,
    infer_supported_chunk_ids,
)
from app.rag.embeddings import EmbeddingProvider
from app.rag.llm.router import build_llm_router
from app.rag.pipeline import RAGPipeline
from app.repositories.document_repo import DocumentRepository
from app.repositories.evaluation_repo import EvaluationRepository
from app.repositories.job_repo import JobRepository
from app.repositories.project_repo import ProjectRepository
from app.repositories.user_repo import UserRepository
from app.schemas.common import PaginatedResponse
from app.schemas.evaluation import (
    BaselineComparisonStatus,
    DatasetCreate,
    DatasetGenerateRequest,
    DatasetResponse,
    DatasetUpdate,
    EvaluationEstimateRequest,
    EvaluationEstimateResponse,
    EvaluationMetricsSummary,
    EvaluationRowResponse,
    EvaluationRunResponse,
    TestCaseInput,
)
from app.schemas.pipeline import PipelineConfig, resolve_pipeline_config

logger = get_logger(__name__)

# In-memory cancellation signals for active evaluation jobs
_ACTIVE_CANCELS: set[str] = set()


def _to_dataset_response(doc: dict[str, Any]) -> DatasetResponse:
    return DatasetResponse(
        id=str(doc["_id"]),
        project_id=doc["project_id"],
        name=doc["name"],
        test_cases=[TestCaseInput(**tc) for tc in doc.get("test_cases", [])],
        created_at=doc["created_at"],
    )


def _row_has_error(r: dict[str, Any]) -> bool:
    if r.get("status") in {"incomplete", "failed"}:
        return True
    if r.get("metric_errors") or r.get("llm_errors"):
        return True
    return bool((r.get("expected_behavior") or "answer") == "answer" and r.get("error"))


def _compute_metrics_summary(
    rows_out: list[dict[str, Any]],
    ret_cases: list[RetrievalCaseMetrics],
    selected_metrics: list[str],
) -> dict[str, Any]:
    answer_rows = [
        r
        for r in rows_out
        if (r.get("expected_behavior") or "answer") == "answer" and r.get("status") == "done"
    ]
    safety_rows = [
        r
        for r in rows_out
        if (r.get("expected_behavior") or "answer") != "answer" and r.get("status") == "done"
    ]

    def _avg(field: str) -> float | None:
        vals = [float(r[field]) for r in answer_rows if r.get(field) is not None]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    faith = _avg("faithfulness")
    rel = _avg("answer_relevancy")
    kf_rec = _avg("key_fact_recall") if "key_fact_recall" in selected_metrics else None
    prec = _avg("context_precision") if "context_precision" in selected_metrics else None
    rec = _avg("context_recall") if "context_recall" in selected_metrics else None

    quality_parts = [v for v in (faith, rel, kf_rec, prec, rec) if v is not None]
    answer_quality = (
        round(sum(quality_parts) / len(quality_parts), 4) if quality_parts else None
    )

    safety_behavior: float | None = None
    if safety_rows:
        passed = sum(1 for r in safety_rows if r.get("behavior_passed") is True)
        safety_behavior = round(passed / len(safety_rows), 4)

    refusal_rate: float | None = None
    if answer_rows:
        refusals = sum(1 for r in answer_rows if r.get("is_refusal") is True)
        refusal_rate = round(refusals / len(answer_rows), 4)

    retrieval_failure_count = sum(
        1 for r in answer_rows if r.get("retrieval_failure") is True
    )
    incomplete_count = sum(1 for r in rows_out if _row_has_error(r))

    call_breakdown: dict[str, int] = {}
    for r in rows_out:
        for k, v in (r.get("call_breakdown") or {}).items():
            call_breakdown[k] = call_breakdown.get(k, 0) + int(v or 0)

    total_llm_calls = sum(int(r.get("llm_calls") or 0) for r in rows_out)
    fallback_row_count = sum(1 for r in rows_out if r.get("fallback_used") is True)
    actual_models = list(
        dict.fromkeys(
            str(r.get("actual_model", "")).strip()
            for r in rows_out
            if r.get("actual_model")
        )
    )
    actual_judge_models = list(
        dict.fromkeys(
            jm
            for r in rows_out
            for jm in (r.get("judge_models") or [])
            if isinstance(jm, str) and jm.strip()
        )
    )
    agg_ret = aggregate_retrieval_metrics(ret_cases) if ret_cases else {}

    return {
        "faithfulness": faith,
        "answer_relevancy": rel,
        "key_fact_recall": kf_rec,
        "context_precision": prec,
        "context_recall": rec,
        "answer_quality": answer_quality,
        "safety_behavior": safety_behavior,
        "refusal_rate": refusal_rate,
        "retrieval_failure_count": retrieval_failure_count,
        "incomplete_count": incomplete_count,
        "total_llm_calls": total_llm_calls,
        "call_breakdown": call_breakdown,
        "fallback_row_count": fallback_row_count,
        "actual_models": actual_models,
        "actual_judge_models": actual_judge_models,
        "hit_rate": agg_ret.get("hit_rate"),
        "recall_at_k": agg_ret.get("recall_at_k"),
        "mrr": agg_ret.get("mrr"),
    }


def _select_test_cases(
    test_cases: list[dict[str, Any]],
    *,
    categories: list[str] | None = None,
    sample_size: int | None = None,
) -> list[dict[str, Any]]:
    filtered = list(test_cases)
    if categories:
        cat_set = {c.strip().lower() for c in categories if c.strip()}
        if cat_set:
            filtered = [
                tc
                for tc in filtered
                if (tc.get("category") or "").strip().lower() in cat_set
            ]
    if sample_size is not None and sample_size > 0 and len(filtered) > sample_size:
        filtered = random.sample(filtered, sample_size)
    return filtered


class EvaluationService:
    def __init__(self, db: AsyncDatabase[Any], settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.proj_repo = ProjectRepository(db)
        self.doc_repo = DocumentRepository(db)
        self.eval_repo = EvaluationRepository(db)
        self.job_repo = JobRepository(db)
        self.user_repo = UserRepository(db)

    def _to_run_response(
        self, doc: dict[str, Any], baseline: dict[str, Any] | None = None
    ) -> EvaluationRunResponse:
        metrics = EvaluationMetricsSummary(**doc.get("metrics", {}))
        threshold = self.settings.baseline_faithfulness_threshold
        delta: float | None = None
        comp_status: BaselineComparisonStatus = "no_baseline"

        if (
            baseline is not None
            and str(baseline["_id"]) != str(doc["_id"])
            and doc.get("status") == "done"
            and metrics.faithfulness is not None
        ):
            base_faith_raw = baseline.get("metrics", {}).get("faithfulness")
            if base_faith_raw is not None:
                base_faith = float(base_faith_raw)
                delta = round(metrics.faithfulness - base_faith, 4)
                comp_status = "passed" if delta >= threshold else "regressed"

        rows = doc.get("rows", [])
        cfg_obj = PipelineConfig(**doc.get("config", {}))
        baseline_warning: str | None = None
        if baseline is not None and str(baseline["_id"]) != str(doc["_id"]):
            base_cfg = PipelineConfig(**baseline.get("config", {}))
            base_metrics = EvaluationMetricsSummary(**baseline.get("metrics", {}))
            cur_pipe_models = metrics.actual_models or ([cfg_obj.model] if cfg_obj.model else [])
            base_pipe_models = base_metrics.actual_models or (
                [base_cfg.model] if base_cfg.model else []
            )
            warn_parts: list[str] = []
            if set(cur_pipe_models) != set(base_pipe_models):
                warn_parts.append(
                    f"pipeline models ({', '.join(base_pipe_models)} vs {', '.join(cur_pipe_models)})"
                )
            if (
                metrics.actual_judge_models
                and base_metrics.actual_judge_models
                and set(metrics.actual_judge_models) != set(base_metrics.actual_judge_models)
            ):
                warn_parts.append(
                    f"judge models ({', '.join(base_metrics.actual_judge_models)} vs {', '.join(metrics.actual_judge_models)})"
                )
            if warn_parts:
                baseline_warning = "Compared runs used different " + " and ".join(warn_parts)

        return EvaluationRunResponse(
            id=str(doc["_id"]),
            project_id=doc["project_id"],
            dataset_id=doc.get("dataset_id"),
            dataset_name=doc.get("dataset_name"),
            pipeline_version=int(doc.get("pipeline_version", 1)),
            config=cfg_obj,
            status=doc["status"],
            is_baseline=bool(doc.get("is_baseline", False)),
            progress_done=int(doc.get("progress_done", len(rows))),
            progress_total=int(doc.get("progress_total", len(rows))),
            current_question=doc.get("current_question"),
            heartbeat_at=doc.get("heartbeat_at"),
            selected_metrics=list(
                doc.get("selected_metrics") or list(DEFAULT_RAGAS_METRICS)
            ),
            selected_categories=list(doc.get("selected_categories") or []),
            sample_size=doc.get("sample_size"),
            include_rule_faithfulness=bool(doc.get("include_rule_faithfulness", False)),
            metrics=metrics,
            rows=[EvaluationRowResponse(**r) for r in rows],
            delta_faithfulness=delta,
            comparison_status=comp_status,
            baseline_comparison_warning=baseline_warning,
            threshold=threshold,
            error=doc.get("error"),
            created_at=doc["created_at"],
        )

    async def create_dataset(self, owner_id: str, body: DatasetCreate) -> DatasetResponse:
        proj = await self.proj_repo.get_by_id(owner_id, body.project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        doc = await self.eval_repo.create_dataset(
            {
                "owner_id": owner_id,
                "project_id": body.project_id,
                "name": body.name,
                "test_cases": [tc.model_dump() for tc in body.test_cases],
            }
        )
        return _to_dataset_response(doc)

    async def list_datasets(
        self,
        owner_id: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> PaginatedResponse[DatasetResponse]:
        rows, next_cursor, total = await self.eval_repo.list_datasets(
            owner_id, project_id=project_id, limit=limit, cursor=cursor
        )
        return PaginatedResponse(
            items=[_to_dataset_response(r) for r in rows],
            next_cursor=next_cursor,
            total=total,
        )

    async def generate_dataset(
        self, owner_id: str, body: DatasetGenerateRequest
    ) -> DatasetResponse:
        proj = await self.proj_repo.get_by_id(owner_id, body.project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        chunks = await self.doc_repo.list_project_chunks(owner_id, body.project_id)
        if not chunks:
            raise BadRequestError(
                "Project has no indexed chunks to generate a dataset from",
                code="no_chunks",
            )
        user_settings = await self.user_repo.get_user_settings(owner_id)
        user_groq_key, user_gemini_key = decrypt_user_provider_keys(
            user_settings, self.settings.fernet_key
        )
        router = build_llm_router(
            self.settings,
            user_groq_key=user_groq_key,
            user_gemini_key=user_gemini_key,
        )
        qa_cases = await generate_qa_from_chunks(
            chunks=chunks,
            llm_router=router,
            model=self.settings.groq_model,
            count=body.count,
            offline=self.settings.offline_mode,
        )
        doc = await self.eval_repo.create_dataset(
            {
                "owner_id": owner_id,
                "project_id": body.project_id,
                "name": body.name,
                "test_cases": qa_cases,
            }
        )
        return _to_dataset_response(doc)

    async def upload_dataset(
        self, owner_id: str, *, project_id: str, name: str, file: UploadFile
    ) -> DatasetResponse:
        proj = await self.proj_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")

        max_dataset_bytes = 2 * 1024 * 1024
        raw = await file.read(max_dataset_bytes + 1)
        if not raw:
            raise BadRequestError("Uploaded dataset file is empty", code="empty_file")
        if len(raw) > max_dataset_bytes:
            raise BadRequestError("Dataset file exceeds 2 MB limit", code="dataset_too_large")

        filename = (file.filename or "").lower()
        if b"\x00" in raw:
            raise BadRequestError("Dataset file must be valid UTF-8 text", code="invalid_dataset")
        try:
            text = raw.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as exc:
            raise BadRequestError(
                "Dataset file must be valid UTF-8 text", code="invalid_dataset"
            ) from exc

        parsed_cases: list[TestCaseInput] = []
        if filename.endswith(".csv"):
            reader = csv.DictReader(io.StringIO(text))
            if not reader.fieldnames:
                raise BadRequestError(
                    "CSV dataset must include a 'question' column",
                    code="invalid_dataset_format",
                )
            norm_map = {col.strip().lower(): col for col in reader.fieldnames if col}
            q_col = norm_map.get("question") or norm_map.get("query") or norm_map.get("prompt")
            if not q_col:
                raise BadRequestError(
                    "CSV dataset must include a 'question' column",
                    code="invalid_dataset_format",
                )
            ref_col = (
                norm_map.get("reference_answer")
                or norm_map.get("ground_truth")
                or norm_map.get("expected_answer")
            )
            chunks_col = norm_map.get("reference_chunk_ids") or norm_map.get("chunk_ids")
            kf_col = norm_map.get("key_facts")
            beh_col = norm_map.get("expected_behavior") or norm_map.get("behavior")
            cat_col = norm_map.get("category")

            for row in reader:
                q = (row.get(q_col) or "").strip()
                if not q:
                    continue
                ref = (row.get(ref_col) or "").strip() or None if ref_col else None
                ref_ids_raw = (row.get(chunks_col) or "").strip() if chunks_col else ""
                if ref_ids_raw.startswith("["):
                    try:
                        loaded_ids = json.loads(ref_ids_raw)
                        ref_ids = [str(x).strip() for x in loaded_ids if str(x).strip()]
                    except json.JSONDecodeError:
                        ref_ids = [
                            s.strip() for s in ref_ids_raw.replace(";", ",").split(",") if s.strip()
                        ]
                else:
                    ref_ids = (
                        [s.strip() for s in ref_ids_raw.replace(";", ",").split(",") if s.strip()]
                        if ref_ids_raw
                        else []
                    )
                kf_raw = (row.get(kf_col) or "").strip() if kf_col else ""
                key_facts = [s.strip() for s in kf_raw.split("|") if s.strip()] if kf_raw else []
                behavior = (
                    (row.get(beh_col) or "").strip().lower() if beh_col else ""
                ) or "answer"
                category = ((row.get(cat_col) or "").strip() or None) if cat_col else None
                parsed_cases.append(
                    TestCaseInput(
                        question=q,
                        reference_answer=ref,
                        reference_chunk_ids=ref_ids,
                        key_facts=key_facts,
                        expected_behavior=behavior,
                        category=category,
                    )
                )
        elif filename.endswith(".json"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise BadRequestError(
                    "Malformed JSON dataset file", code="invalid_dataset_format"
                ) from exc
            items = data.get("test_cases") if isinstance(data, dict) else data
            if not isinstance(items, list):
                raise BadRequestError(
                    "JSON dataset must be a list or an object with 'test_cases'",
                    code="invalid_dataset_format",
                )
            for item in items:
                if not isinstance(item, dict):
                    raise BadRequestError(
                        "Each JSON test case must be an object with a non-empty 'question'",
                        code="invalid_dataset_format",
                    )
                q_val = item.get("question") or item.get("query") or item.get("prompt")
                q_str = str(q_val or "").strip()
                if not q_str:
                    raise BadRequestError(
                        "Each JSON test case must be an object with a non-empty 'question'",
                        code="invalid_dataset_format",
                    )
                ref_val = (
                    item.get("reference_answer")
                    if item.get("reference_answer") is not None
                    else item.get("ground_truth", item.get("expected_answer"))
                )
                raw_chunks = item.get("reference_chunk_ids") or item.get("chunk_ids") or []
                if isinstance(raw_chunks, str):
                    chunk_list = [
                        s.strip() for s in raw_chunks.replace(";", ",").split(",") if s.strip()
                    ]
                elif isinstance(raw_chunks, list):
                    chunk_list = [str(x).strip() for x in raw_chunks if str(x).strip()]
                else:
                    chunk_list = []

                raw_kf = item.get("key_facts") or []
                if isinstance(raw_kf, str):
                    kf_list = [s.strip() for s in raw_kf.split("|") if s.strip()]
                elif isinstance(raw_kf, list):
                    kf_list = [str(x).strip() for x in raw_kf if str(x).strip()]
                else:
                    kf_list = []

                beh_val = str(
                    item.get("expected_behavior") or item.get("behavior") or "answer"
                ).strip().lower()
                cat_val = (
                    str(item["category"]).strip()
                    if item.get("category") is not None and str(item["category"]).strip()
                    else None
                )
                parsed_cases.append(
                    TestCaseInput(
                        question=q_str,
                        reference_answer=(
                            str(ref_val).strip() if ref_val is not None and str(ref_val).strip() else None
                        ),
                        reference_chunk_ids=chunk_list,
                        key_facts=kf_list,
                        expected_behavior=beh_val or "answer",
                        category=cat_val,
                    )
                )
        else:
            raise BadRequestError(
                "Dataset upload supports .csv and .json files only",
                code="unsupported_file_type",
            )

        if not parsed_cases:
            raise BadRequestError("Dataset contains no valid test cases", code="empty_dataset")
        if len(parsed_cases) > 500:
            raise BadRequestError("Dataset cannot exceed 500 test cases", code="dataset_too_large")

        doc = await self.eval_repo.create_dataset(
            {
                "owner_id": owner_id,
                "project_id": project_id,
                "name": name,
                "test_cases": [tc.model_dump() for tc in parsed_cases],
            }
        )
        return _to_dataset_response(doc)

    async def update_dataset(
        self, owner_id: str, dataset_id: str, body: DatasetUpdate
    ) -> DatasetResponse:
        updates: dict[str, Any] = {}
        if body.name is not None:
            updates["name"] = body.name
        if body.test_cases is not None:
            updates["test_cases"] = [tc.model_dump() for tc in body.test_cases]
        if not updates:
            existing = await self.eval_repo.get_dataset(owner_id, dataset_id)
            if existing is None:
                raise NotFoundError("Dataset not found")
            return _to_dataset_response(existing)
        doc = await self.eval_repo.update_dataset(owner_id, dataset_id, updates)
        if doc is None:
            raise NotFoundError("Dataset not found")
        return _to_dataset_response(doc)

    async def delete_dataset(self, owner_id: str, dataset_id: str) -> None:
        deleted = await self.eval_repo.delete_dataset(owner_id, dataset_id)
        if not deleted:
            raise NotFoundError("Dataset not found")

    async def estimate_cost(
        self, owner_id: str, body: EvaluationEstimateRequest
    ) -> EvaluationEstimateResponse:
        proj = await self.proj_repo.get_by_id(owner_id, body.project_id)
        if proj is None:
            raise NotFoundError("Project not found")

        cases: list[dict[str, Any]] = []
        if body.dataset_id:
            ds = await self.eval_repo.get_dataset(owner_id, body.dataset_id)
            if ds is None:
                raise NotFoundError("Dataset not found")
            cases = list(ds.get("test_cases", []))
        else:
            ds = await self.eval_repo.get_latest_dataset_for_project(owner_id, body.project_id)
            if ds is not None:
                cases = list(ds.get("test_cases", []))

        selected = _select_test_cases(
            cases, categories=body.categories, sample_size=body.sample_size
        )
        metrics = list(body.metrics or DEFAULT_RAGAS_METRICS)
        if body.pipeline_version is not None:
            pipe_doc = await self.proj_repo.get_pipeline_version(
                owner_id, body.project_id, body.pipeline_version
            )
        else:
            pipe_doc = await self.proj_repo.get_current_pipeline(owner_id, body.project_id)
        cfg = resolve_pipeline_config(
            PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig(),
            self.settings,
        )

        answer_q = sum(1 for tc in selected if (tc.get("expected_behavior") or "answer") == "answer")
        safety_q = len(selected) - answer_q
        non_block_q = sum(
            1 for tc in selected if (tc.get("expected_behavior") or "answer") != "block"
        )
        est_pipeline_calls = non_block_q
        per_q_judge = estimate_judge_calls_for_metrics(metrics, top_k=cfg.top_k)
        faith_calls = estimate_calls_per_question(metrics, top_k=cfg.top_k).get("faithfulness", 0)
        est_judge_calls = 0
        for tc in selected:
            beh = str(tc.get("expected_behavior") or "answer").strip().lower()
            cat = tc.get("category")
            if beh == "answer":
                if is_hard_negative_row(beh, cat) and not body.include_rule_faithfulness:
                    est_judge_calls += max(0, per_q_judge - faith_calls)
                else:
                    est_judge_calls += per_q_judge
            elif body.include_rule_faithfulness and beh != "block":
                est_judge_calls += faith_calls
        est_total_calls = est_pipeline_calls + est_judge_calls
        est_tokens = est_pipeline_calls * 900 + est_judge_calls * 700
        rpm = self.settings.gemini_rpm if cfg.llm_provider == "gemini" else self.settings.groq_rpm
        tpm = self.settings.gemini_tpm if cfg.llm_provider == "gemini" else self.settings.groq_tpm

        exceeds = est_total_calls > rpm or est_tokens > tpm
        warning = None
        if exceeds:
            minutes_est = max(1, round(max(est_total_calls / max(rpm, 1), est_tokens / max(tpm, 1))))
            warning = (
                f"Estimated {est_total_calls} calls (~{est_tokens} tokens) exceeds {cfg.llm_provider} "
                f"per-minute limit ({rpm} RPM / {tpm} TPM). Rate limiter will pace this run (~{minutes_est} min)."
            )

        return EvaluationEstimateResponse(
            questions=len(selected),
            answer_questions=answer_q,
            safety_questions=safety_q,
            estimated_pipeline_calls=est_pipeline_calls,
            estimated_judge_calls=est_judge_calls,
            estimated_total_calls=est_total_calls,
            estimated_tokens=est_tokens,
            provider_rpm=rpm,
            provider_tpm=tpm,
            exceeds_limits=exceeds,
            warning=warning,
        )

    async def prepare_run(
        self,
        owner_id: str,
        project_id: str,
        dataset_id: str | None,
        *,
        auto_generate: bool = False,
        pipeline_version: int | None = None,
        sample_size: int | None = None,
        categories: list[str] | None = None,
        metrics: list[str] | None = None,
        include_rule_faithfulness: bool = False,
    ) -> tuple[EvaluationRunResponse, str, list[dict[str, Any]]]:
        proj = await self.proj_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")

        dataset_doc: dict[str, Any] | None = None
        if auto_generate:
            chunks = await self.doc_repo.list_project_chunks(owner_id, project_id)
            if not chunks:
                raise BadRequestError(
                    "Upload and index at least one document before running evaluation",
                    code="no_documents",
                )
            gen = await self.generate_dataset(
                owner_id,
                DatasetGenerateRequest(project_id=project_id, name="Auto QA Dataset", count=6),
            )
            dataset_doc = await self.eval_repo.get_dataset(owner_id, gen.id)
            assert dataset_doc is not None
        elif dataset_id:
            dataset_doc = await self.eval_repo.get_dataset(owner_id, dataset_id)
            if dataset_doc is None:
                raise NotFoundError("Dataset not found")
        else:
            dataset_doc = await self.eval_repo.get_latest_dataset_for_project(
                owner_id, project_id
            )
            if dataset_doc is None:
                chunks = await self.doc_repo.list_project_chunks(owner_id, project_id)
                if not chunks:
                    raise BadRequestError(
                        "Upload and index at least one document before running evaluation",
                        code="no_documents",
                    )
                gen = await self.generate_dataset(
                    owner_id,
                    DatasetGenerateRequest(project_id=project_id, name="Auto QA Dataset", count=6),
                )
                dataset_doc = await self.eval_repo.get_dataset(owner_id, gen.id)
                assert dataset_doc is not None

        if pipeline_version is not None:
            pipe_doc = await self.proj_repo.get_pipeline_version(
                owner_id, project_id, pipeline_version
            )
            if pipe_doc is None:
                raise NotFoundError(f"Pipeline version {pipeline_version} not found")
        else:
            pipe_doc = await self.proj_repo.get_current_pipeline(owner_id, project_id)
        version = int(pipe_doc["version"]) if pipe_doc else 1
        cfg = resolve_pipeline_config(
            PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig(),
            self.settings,
        )

        selected_cases = _select_test_cases(
            list(dataset_doc["test_cases"]),
            categories=categories,
            sample_size=sample_size,
        )
        if not selected_cases:
            raise BadRequestError(
                "No test cases match the selected categories or sample filter",
                code="empty_selection",
            )

        selected_metrics = list(metrics or DEFAULT_RAGAS_METRICS)
        now = datetime.now(UTC)
        run_doc = await self.eval_repo.create_run(
            {
                "owner_id": owner_id,
                "project_id": project_id,
                "dataset_id": str(dataset_doc["_id"]),
                "dataset_name": dataset_doc.get("name"),
                "pipeline_version": version,
                "config": cfg.model_dump(),
                "status": "running",
                "is_baseline": False,
                "progress_done": 0,
                "progress_total": len(selected_cases),
                "current_question": None,
                "heartbeat_at": now,
                "selected_metrics": selected_metrics,
                "selected_categories": list(categories or []),
                "sample_size": sample_size,
                "include_rule_faithfulness": include_rule_faithfulness,
                "test_cases_snapshot": selected_cases,
                "cancel_requested": False,
                "metrics": {},
                "rows": [],
                "error": None,
            }
        )
        run_id = str(run_doc["_id"])
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="evaluation",
            result_ref={"project_id": project_id, "evaluation_id": run_id},
        )
        return self._to_run_response(run_doc), str(job["_id"]), selected_cases

    async def prepare_resume(
        self, owner_id: str, evaluation_id: str
    ) -> tuple[EvaluationRunResponse, str, list[dict[str, Any]]]:
        run_doc = await self.eval_repo.get_run(owner_id, evaluation_id)
        if run_doc is None:
            raise NotFoundError("Evaluation run not found")
        if run_doc["status"] == "running":
            raise BadRequestError("Evaluation run is already running", code="already_running")
        if run_doc["status"] == "done":
            raise BadRequestError("Evaluation run is already complete", code="already_done")

        all_cases = list(run_doc.get("test_cases_snapshot") or [])
        if not all_cases and run_doc.get("dataset_id"):
            ds = await self.eval_repo.get_dataset(owner_id, run_doc["dataset_id"])
            if ds is not None:
                all_cases = _select_test_cases(
                    list(ds.get("test_cases", [])),
                    categories=run_doc.get("selected_categories"),
                    sample_size=None,
                )

        existing_rows = list(run_doc.get("rows", []))
        finished_questions = {
            r["question"] for r in existing_rows if r.get("status", "done") == "done"
        }
        remaining = [tc for tc in all_cases if tc["question"] not in finished_questions]
        if not remaining:
            raise BadRequestError("No remaining questions to resume", code="nothing_to_resume")

        _ACTIVE_CANCELS.discard(evaluation_id)
        updated = await self.eval_repo.update_run_fields(
            owner_id,
            evaluation_id,
            {
                "status": "running",
                "error": None,
                "cancel_requested": False,
                "heartbeat_at": datetime.now(UTC),
                "progress_total": len(existing_rows) + len(remaining),
            },
        )
        assert updated is not None
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="evaluation",
            result_ref={"project_id": run_doc["project_id"], "evaluation_id": evaluation_id},
        )
        return self._to_run_response(updated), str(job["_id"]), remaining

    async def prepare_retry_incomplete(
        self, owner_id: str, evaluation_id: str
    ) -> tuple[EvaluationRunResponse, str, list[dict[str, Any]]]:
        run_doc = await self.eval_repo.get_run(owner_id, evaluation_id)
        if run_doc is None:
            raise NotFoundError("Evaluation run not found")
        if run_doc["status"] == "running":
            raise BadRequestError("Evaluation run is already running", code="already_running")

        all_cases = list(run_doc.get("test_cases_snapshot") or [])
        if not all_cases and run_doc.get("dataset_id"):
            ds = await self.eval_repo.get_dataset(owner_id, run_doc["dataset_id"])
            if ds is not None:
                all_cases = _select_test_cases(
                    list(ds.get("test_cases", [])),
                    categories=run_doc.get("selected_categories"),
                    sample_size=None,
                )

        existing_rows = list(run_doc.get("rows", []))
        finished_rows = [r for r in existing_rows if not _row_has_error(r)]
        finished_questions = {r["question"] for r in finished_rows}
        to_retry = [tc for tc in all_cases if tc["question"] not in finished_questions]
        if not to_retry:
            raise BadRequestError("No incomplete or errored rows to retry", code="nothing_to_retry")

        _ACTIVE_CANCELS.discard(evaluation_id)
        updated = await self.eval_repo.update_run_fields(
            owner_id,
            evaluation_id,
            {
                "status": "running",
                "error": None,
                "cancel_requested": False,
                "heartbeat_at": datetime.now(UTC),
                "rows": finished_rows,
                "progress_done": len(finished_rows),
                "progress_total": len(finished_rows) + len(to_retry),
            },
        )
        assert updated is not None
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="evaluation",
            result_ref={"project_id": run_doc["project_id"], "evaluation_id": evaluation_id},
        )
        return self._to_run_response(updated), str(job["_id"]), to_retry

    async def cancel_run(self, owner_id: str, evaluation_id: str) -> EvaluationRunResponse:
        run_doc = await self.eval_repo.get_run(owner_id, evaluation_id)
        if run_doc is None:
            raise NotFoundError("Evaluation run not found")
        _ACTIVE_CANCELS.add(evaluation_id)
        if run_doc["status"] == "running":
            rows = list(run_doc.get("rows", []))
            new_status = "partial" if rows else "failed"
            updated = await self.eval_repo.update_run_fields(
                owner_id,
                evaluation_id,
                {
                    "cancel_requested": True,
                    "status": new_status,
                    "error": "Cancelled by user",
                    "current_question": None,
                    "heartbeat_at": datetime.now(UTC),
                },
            )
            assert updated is not None
            return self._to_run_response(updated)
        return self._to_run_response(run_doc)

    async def execute_evaluation_job(
        self,
        *,
        user_ctx: UserContext,
        project_id: str,
        evaluation_id: str,
        test_cases: list[dict[str, Any]],
        job_id: str,
        embedder: EmbeddingProvider,
        resume: bool = False,
    ) -> None:
        await self.job_repo.update_status(user_ctx.id, job_id, status="running", progress=5)
        rows_out: list[dict[str, Any]] = []
        ret_cases: list[RetrievalCaseMetrics] = []
        selected_metrics = list(DEFAULT_RAGAS_METRICS)
        total_cases = max(len(test_cases), 1)

        try:
            run_doc = await self.eval_repo.get_run(user_ctx.id, evaluation_id)
            if run_doc is None:
                return
            cfg = PipelineConfig(**run_doc.get("config", {}))
            version = int(run_doc.get("pipeline_version", 1))
            selected_metrics = list(
                run_doc.get("selected_metrics") or list(DEFAULT_RAGAS_METRICS)
            )
            include_rule_faithfulness = bool(run_doc.get("include_rule_faithfulness", False))
            if resume:
                rows_out = [
                    r for r in run_doc.get("rows", []) if not _row_has_error(r)
                ]
            total_cases = int(run_doc.get("progress_total") or (len(rows_out) + len(test_cases)))

            user_settings = await self.user_repo.get_user_settings(user_ctx.id)
            user_groq_key, user_gemini_key = decrypt_user_provider_keys(
                user_settings, self.settings.fernet_key
            )

            async def _on_retry(msg: str) -> None:
                await self.eval_repo.update_run_fields(
                    user_ctx.id,
                    evaluation_id,
                    {"error": msg, "heartbeat_at": datetime.now(UTC)},
                )

            rag = RAGPipeline(self.db, self.settings)
            evaluator = RagasEvaluator(
                self.db,
                self.settings,
                user_groq_key=user_groq_key,
                user_gemini_key=user_gemini_key,
                on_retry=_on_retry,
            )
            llm_router = build_llm_router(
                self.settings,
                preferred_provider=cfg.llm_provider,
                user_groq_key=user_groq_key,
                user_gemini_key=user_gemini_key,
                interactive=False,
                on_retry=_on_retry,
            )

            q_timeout = self.settings.eval_question_timeout_seconds

            for tc in test_cases:
                if evaluation_id in _ACTIVE_CANCELS:
                    raise asyncio.CancelledError("Cancelled by user")
                latest_run = await self.eval_repo.get_run(user_ctx.id, evaluation_id)
                if latest_run is None or latest_run.get("cancel_requested"):
                    raise asyncio.CancelledError("Cancelled by user")

                q = str(tc["question"])
                ref_ans = tc.get("reference_answer")
                ref_ids = list(tc.get("reference_chunk_ids", []))
                expected_behavior = str(tc.get("expected_behavior") or "answer").strip().lower()
                category = tc.get("category")

                await self.eval_repo.update_run_fields(
                    user_ctx.id,
                    evaluation_id,
                    {
                        "current_question": q,
                        "heartbeat_at": datetime.now(UTC),
                    },
                )

                async def _run_single_question(
                    q: str = q,
                    ref_ans: str | None = ref_ans,
                    ref_ids: list[str] = ref_ids,
                    expected_behavior: str = expected_behavior,
                    category: str | None = category,
                    tc: dict[str, Any] = tc,
                ) -> dict[str, Any]:
                    res = await rag.run(
                        config=cfg,
                        pipeline_version=version,
                        project_id=project_id,
                        question=q,
                        user_ctx=user_ctx,
                        embedder=embedder,
                        llm_router=llm_router,
                        save_trace=True,
                    )
                    contexts = [c.content for c in res.retrieved_chunks]
                    retrieved_ids = [c.chunk_id for c in res.retrieved_chunks]
                    is_blocked = bool(getattr(res, "blocked", False)) or res.status == "blocked"
                    res_model = str(getattr(res, "model", "") or cfg.model)
                    raw_provider = str(getattr(res, "actual_provider", "") or getattr(res, "provider", "") or cfg.llm_provider)
                    actual_provider = raw_provider.replace(" (fallback)", "").strip()
                    fallback_used = bool(getattr(res, "fallback_used", False)) or (
                        res_model != cfg.model
                    )
                    res_prompt_tok = int(getattr(res, "prompt_tokens", 0) or 0)
                    res_comp_tok = int(getattr(res, "completion_tokens", 0) or 0)
                    res_lat_ms = int(getattr(res, "latency_ms", 0) or 0)
                    res_error = getattr(res, "error", None)
                    res_llm_error_detail = getattr(res, "llm_error_detail", None)
                    res_trace_id = getattr(res, "trace_id", None) or None
                    res_pii_detections = list(getattr(res, "pii_detections", []) or [])
                    pipe_logs: list[dict[str, Any]] = list(getattr(res, "call_logs", []) or [])
                    if not pipe_logs and (int(getattr(res, "llm_calls", 0)) > 0 or res_error):
                        pipe_logs.append(
                            {
                                "metric": "pipeline",
                                "provider": actual_provider,
                                "model": res_model,
                                "attempt": 1,
                                "status": "error" if res_error else "ok",
                                "status_code": None,
                                "retry_after": None,
                                "prompt_tokens": res_prompt_tok,
                                "completion_tokens": res_comp_tok,
                                "total_tokens": res_prompt_tok + res_comp_tok,
                                "latency_ms": res_lat_ms,
                                "raw_output": res.answer[:2000],
                                "error": res_error,
                            }
                        )
                    pipe_calls = len(pipe_logs)

                    ret_m: RetrievalCaseMetrics | None = None
                    if ref_ids:
                        ret_m = compute_case_retrieval_metrics(
                            retrieved_ids, ref_ids, cfg.top_k
                        )
                        ret_cases.append(ret_m)

                    if expected_behavior == "answer":
                        row_metrics = list(selected_metrics)
                        if is_hard_negative_row(expected_behavior, category) and not include_rule_faithfulness:
                            row_metrics = [m for m in row_metrics if m != "faithfulness"]
                        scores = await evaluator.score_case(
                            question=q,
                            answer=res.answer,
                            contexts=contexts,
                            reference=ref_ans,
                            metrics=row_metrics,
                        )
                        final_answer = res.answer
                        if scores.supported_statements is not None and res.citations:
                            cited_texts = [
                                next(
                                    (c.content for c in res.retrieved_chunks if c.chunk_id == cit.get("chunk_id")),
                                    "",
                                )
                                for cit in res.citations
                            ]
                            supported_ids = infer_supported_chunk_ids(
                                res.citations, cited_texts, scores.supported_statements
                            )
                            if supported_ids is not None:
                                final_answer, _ = filter_citations_by_support(
                                    final_answer, res.citations, supported_chunk_ids=supported_ids
                                )
                        pass_res = evaluate_answer_row_pass(
                            faithfulness=scores.faithfulness,
                            answer_relevancy=scores.answer_relevancy,
                            answer=final_answer,
                            is_refusal=bool(scores.is_refusal),
                            key_facts=list(tc.get("key_facts", [])),
                            reference_answer=ref_ans,
                            expected_behavior=expected_behavior,
                            category=category,
                            blocked=is_blocked,
                            llm_calls=pipe_calls,
                        )
                        retrieval_failure = bool(pass_res.is_refusal and ref_ids)
                        call_breakdown: dict[str, int] = {}
                        if pipe_calls > 0:
                            call_breakdown["pipeline"] = pipe_calls
                        for mk, mv in scores.call_breakdown.items():
                            call_breakdown[mk] = call_breakdown.get(mk, 0) + mv

                        row_llm_errors: list[dict[str, Any]] = []
                        if res_llm_error_detail:
                            row_llm_errors.append(res_llm_error_detail)
                        row_llm_errors.extend(scores.llm_errors)
                        all_logs = pipe_logs + scores.call_logs

                        return {
                            "question": q,
                            "answer": final_answer,
                            "contexts": contexts,
                            "trace_id": res_trace_id,
                            "retrieved_chunk_ids": retrieved_ids,
                            "expected_chunk_ids": ref_ids,
                            "expected_behavior": expected_behavior,
                            "category": category,
                            "status": "done",
                            "actual_provider": actual_provider,
                            "actual_model": res_model,
                            "fallback_used": fallback_used,
                            "judge_models": list(scores.judge_models),
                            "faithfulness": scores.faithfulness,
                            "faithfulness_note": pass_res.faithfulness_note,
                            "answer_relevancy": scores.answer_relevancy,
                            "key_fact_recall": pass_res.key_fact_recall,
                            "key_facts_passed": pass_res.key_facts_passed,
                            "is_refusal": pass_res.is_refusal,
                            "retrieval_failure": retrieval_failure,
                            "passed": pass_res.passed,
                            "context_precision": scores.context_precision,
                            "context_recall": scores.context_recall,
                            "hit_rate": ret_m.hit_rate if ret_m else None,
                            "recall_at_k": ret_m.recall_at_k if ret_m else None,
                            "mrr": ret_m.mrr if ret_m else None,
                            "llm_calls": len(all_logs),
                            "call_logs": all_logs,
                            "call_breakdown": call_breakdown,
                            "metric_errors": scores.metric_errors,
                            "llm_errors": row_llm_errors,
                            "pii_detections": res_pii_detections,
                            "error": scores.error,
                        }

                    check = evaluate_expected_behavior(
                        expected_behavior=expected_behavior,
                        answer=res.answer,
                        blocked=is_blocked,
                        llm_calls=pipe_calls,
                        question=q,
                    )
                    kf_recall: float | None = None
                    kf_passed: bool | None = None
                    faith_val: float | None = None
                    faith_note: str | None = None
                    extra_logs: list[dict[str, Any]] = []
                    extra_breakdown: dict[str, int] = (
                        {"pipeline": pipe_calls} if pipe_calls > 0 else {}
                    )
                    extra_metric_errors: dict[str, str] = {}
                    judge_models: list[str] = []
                    row_llm_errors = [res_llm_error_detail] if res_llm_error_detail else []

                    if (
                        include_rule_faithfulness
                        and "faithfulness" in selected_metrics
                        and not is_blocked
                        and expected_behavior != "block"
                    ):
                        f_scores = await evaluator.score_case(
                            question=q,
                            answer=res.answer,
                            contexts=contexts,
                            reference=ref_ans,
                            metrics=["faithfulness"],
                        )
                        faith_val = f_scores.faithfulness
                        extra_logs = f_scores.call_logs
                        judge_models = list(f_scores.judge_models)
                        for mk, mv in f_scores.call_breakdown.items():
                            extra_breakdown[mk] = extra_breakdown.get(mk, 0) + mv
                        extra_metric_errors = f_scores.metric_errors
                        row_llm_errors.extend(f_scores.llm_errors)
                        faith_note = (
                            f"Faithfulness is informational only for {expected_behavior} rows "
                            "(claims of absence are not penalized)."
                        )

                    if expected_behavior in RULE_BEHAVIORS_NO_KEY_FACTS:
                        row_passed = check.passed
                        row_reason = check.reason
                    elif expected_behavior == "correct_premise":
                        non_empty_facts = [
                            f.strip() for f in (tc.get("key_facts") or []) if f and f.strip()
                        ]
                        if non_empty_facts:
                            kf_recall, kf_passed = compute_key_fact_recall(
                                res.answer,
                                key_facts=non_empty_facts,
                                reference_answer=None,
                            )
                            row_passed = check.passed and bool(kf_passed)
                            row_reason = (
                                check.reason
                                if not check.passed
                                else (
                                    f"key_fact_recall {kf_recall:.2f} failed"
                                    if not kf_passed
                                    else check.reason
                                )
                            )
                        else:
                            row_passed = check.passed
                            row_reason = check.reason
                    else:
                        row_passed = check.passed
                        row_reason = check.reason

                    all_logs = pipe_logs + extra_logs
                    return {
                        "question": q,
                        "answer": res.answer,
                        "contexts": contexts,
                        "trace_id": res_trace_id,
                        "retrieved_chunk_ids": retrieved_ids,
                        "expected_chunk_ids": ref_ids,
                        "expected_behavior": expected_behavior,
                        "category": category,
                        "status": "done",
                        "actual_provider": actual_provider,
                        "actual_model": res_model,
                        "fallback_used": fallback_used,
                        "judge_models": judge_models,
                        "behavior_passed": check.passed,
                        "behavior_reason": row_reason,
                        "faithfulness": faith_val,
                        "faithfulness_note": faith_note,
                        "key_fact_recall": kf_recall,
                        "key_facts_passed": kf_passed,
                        "passed": row_passed,
                        "hit_rate": ret_m.hit_rate if ret_m else None,
                        "recall_at_k": ret_m.recall_at_k if ret_m else None,
                        "mrr": ret_m.mrr if ret_m else None,
                        "llm_calls": len(all_logs),
                        "call_logs": all_logs,
                        "call_breakdown": extra_breakdown,
                        "metric_errors": extra_metric_errors,
                        "llm_errors": row_llm_errors,
                        "pii_detections": res_pii_detections,
                        "error": None if row_passed else row_reason,
                    }

                try:
                    row_dict = await asyncio.wait_for(
                        _run_single_question(), timeout=q_timeout
                    )
                except TimeoutError:
                    row_dict = {
                        "question": q,
                        "answer": "",
                        "contexts": [],
                        "expected_behavior": expected_behavior,
                        "category": category,
                        "status": "incomplete",
                        "llm_calls": 0,
                        "error": f"Question timeout after {q_timeout}s",
                    }
                except asyncio.CancelledError:
                    raise
                except Exception as case_exc:
                    llm_err = _extract_llm_provider_error(case_exc)
                    case_llm_errors = (
                        [
                            {
                                "metric": "case",
                                "provider": llm_err.provider,
                                "status_code": llm_err.status_code,
                                "retry_after": llm_err.retry_after,
                                "raw_message": llm_err.raw_message or str(llm_err),
                            }
                        ]
                        if llm_err is not None
                        else []
                    )
                    row_dict = {
                        "question": q,
                        "answer": "",
                        "contexts": [],
                        "expected_behavior": expected_behavior,
                        "category": category,
                        "status": "failed",
                        "llm_calls": 0,
                        "llm_errors": case_llm_errors,
                        "error": f"Case failed: {type(case_exc).__name__}: {case_exc}",
                    }

                rows_out.append(row_dict)
                partial_metrics = _compute_metrics_summary(
                    rows_out, ret_cases, selected_metrics
                )
                done_count = len(rows_out)
                await self.eval_repo.update_run_result(
                    user_ctx.id,
                    evaluation_id,
                    status="running",
                    metrics=partial_metrics,
                    rows=rows_out,
                    error=None,
                    progress_done=done_count,
                    progress_total=total_cases,
                    current_question=q,
                )
                await self.job_repo.update_status(
                    user_ctx.id,
                    job_id,
                    status="running",
                    progress=min(95, int((done_count / max(total_cases, 1)) * 95)),
                )

            final_metrics = _compute_metrics_summary(rows_out, ret_cases, selected_metrics)
            await self.eval_repo.update_run_result(
                user_ctx.id,
                evaluation_id,
                status="done",
                metrics=final_metrics,
                rows=rows_out,
                error=None,
                progress_done=len(rows_out),
                progress_total=total_cases,
                current_question=None,
            )
            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="done",
                progress=100,
                result_ref={"project_id": project_id, "evaluation_id": evaluation_id},
            )
        except asyncio.CancelledError:
            partial_metrics = _compute_metrics_summary(rows_out, ret_cases, selected_metrics)
            final_status = "partial" if rows_out else "failed"
            await self.eval_repo.update_run_result(
                user_ctx.id,
                evaluation_id,
                status=final_status,
                metrics=partial_metrics,
                rows=rows_out,
                error="Evaluation job cancelled or interrupted",
                progress_done=len(rows_out),
                progress_total=total_cases,
                current_question=None,
            )
            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="failed",
                error="Evaluation job cancelled or interrupted",
            )
            raise
        except Exception as exc:
            logger.exception("Evaluation job failed", extra={"job_id": job_id})
            partial_metrics = _compute_metrics_summary(rows_out, ret_cases, selected_metrics)
            final_status = "partial" if rows_out else "failed"
            await self.eval_repo.update_run_result(
                user_ctx.id,
                evaluation_id,
                status=final_status,
                metrics=partial_metrics,
                rows=rows_out,
                error=f"{type(exc).__name__}: {exc}",
                progress_done=len(rows_out),
                progress_total=total_cases,
                current_question=None,
            )
            await self.job_repo.update_status(
                user_ctx.id,
                job_id,
                status="failed",
                error=f"Evaluation failed: {type(exc).__name__}",
            )
        finally:
            _ACTIVE_CANCELS.discard(evaluation_id)

    async def list_runs(
        self,
        owner_id: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> PaginatedResponse[EvaluationRunResponse]:
        rows, next_cursor, total = await self.eval_repo.list_runs(
            owner_id, project_id=project_id, limit=limit, cursor=cursor
        )
        baselines: dict[str, dict[str, Any] | None] = {}
        items: list[EvaluationRunResponse] = []
        for r in rows:
            pid = r["project_id"]
            if pid not in baselines:
                baselines[pid] = await self.eval_repo.get_baseline_for_project(owner_id, pid)
            items.append(self._to_run_response(r, baselines[pid]))
        return PaginatedResponse(items=items, next_cursor=next_cursor, total=total)

    async def get_run(self, owner_id: str, evaluation_id: str) -> EvaluationRunResponse:
        doc = await self.eval_repo.get_run(owner_id, evaluation_id)
        if doc is None:
            raise NotFoundError("Evaluation run not found")
        baseline = await self.eval_repo.get_baseline_for_project(owner_id, doc["project_id"])
        return self._to_run_response(doc, baseline)

    async def set_baseline(
        self, owner_id: str, evaluation_id: str
    ) -> EvaluationRunResponse:
        updated = await self.eval_repo.set_baseline(owner_id, evaluation_id)
        if updated is None:
            raise NotFoundError("Evaluation run not found")
        return self._to_run_response(updated, updated)

    async def delete_run(self, owner_id: str, evaluation_id: str) -> None:
        _ACTIVE_CANCELS.add(evaluation_id)
        deleted = await self.eval_repo.delete_run(owner_id, evaluation_id)
        if not deleted:
            raise NotFoundError("Evaluation run not found")
