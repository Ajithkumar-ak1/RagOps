from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from app.core.config import get_settings
from app.evaluation.ragas_runner import RagasEvaluator
from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMProviderError, LLMResult
from app.rag.llm.router import LLMRouter
from app.rag.pipeline import RAGPipeline
from app.schemas.evaluation import EvaluationEstimateRequest
from app.schemas.pipeline import PipelineConfig
from app.services.evaluation_service import EvaluationService


class _Groq429Client(BaseLLMClient):
    provider_name = "groq"
    default_model = "llama-3.3-70b-versatile"

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> LLMResult:
        raise LLMProviderError(
            "Groq HTTP 429: rate limit exceeded",
            provider="groq",
            status_code=429,
            is_transient=True,
            retry_after=1.5,
        )


class _GeminiSuccessClient(BaseLLMClient):
    provider_name = "gemini"
    default_model = "gemini-2.5-flash"

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> LLMResult:
        return LLMResult(
            content="FastAPI is used for the backend.",
            provider="gemini",
            model="gemini-2.5-flash",
            prompt_tokens=30,
            completion_tokens=10,
            total_tokens=40,
            latency_ms=25,
        )


class _FakeCollection:
    async def find_one(self, *args: object, **kwargs: object) -> None:
        return None

    async def update_one(self, *args: object, **kwargs: object) -> None:
        return None

    async def insert_one(self, doc: dict[str, object]) -> SimpleNamespace:
        return SimpleNamespace(inserted_id="trace-1")


class _FakeDB:
    def __getitem__(self, name: str) -> _FakeCollection:
        return _FakeCollection()


@pytest.mark.asyncio
async def test_groq_429_then_gemini_success_logs_two_pipeline_entries_and_calls() -> None:
    router = LLMRouter(
        primary=_Groq429Client(),
        fallback=_GeminiSuccessClient(),
        max_retries=0,
        base_delay_seconds=0.0,
    )
    settings = get_settings().model_copy(update={"offline_mode": True})
    db = _FakeDB()

    pipeline = RAGPipeline(db, settings)  # type: ignore[arg-type]
    pipeline.doc_repo = SimpleNamespace(list_project_chunks=AsyncMock(return_value=[]))  # type: ignore[assignment]
    pipeline.user_repo = SimpleNamespace(get_user_settings=AsyncMock(return_value={}))  # type: ignore[assignment]
    pipeline.trace_repo = SimpleNamespace(create=AsyncMock(return_value={"_id": "trace-1"}))  # type: ignore[assignment]
    pipeline.retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[]))  # type: ignore[assignment]

    fake_embedder = SimpleNamespace(
        model_name="fake-emb",
        embed_query=AsyncMock(return_value=[0.1, 0.2]),
    )
    user_ctx = SimpleNamespace(id="user-1", email="u@example.com", name="User")

    pipe_res = await pipeline.run(
        config=PipelineConfig(),
        pipeline_version=1,
        project_id="proj-1",
        question="What framework is used?",
        user_ctx=user_ctx,  # type: ignore[arg-type]
        embedder=fake_embedder,  # type: ignore[arg-type]
        llm_router=router,
        save_trace=False,
    )

    assert pipe_res.fallback_used is True
    assert pipe_res.actual_provider == "gemini"
    assert pipe_res.model == "gemini-2.5-flash"
    assert pipe_res.llm_calls == 2
    assert len(pipe_res.call_logs) == 2
    assert pipe_res.call_logs[0]["provider"] == "groq"
    assert pipe_res.call_logs[0]["status_code"] == 429
    assert pipe_res.call_logs[0]["retry_after"] == 1.5
    assert pipe_res.call_logs[1]["provider"] == "gemini"
    assert pipe_res.call_logs[1]["model"] == "gemini-2.5-flash"
    assert pipe_res.call_logs[1]["status"] == "ok"

    evaluator = RagasEvaluator(db, settings)  # type: ignore[arg-type]
    scores = await evaluator.score_case(
        question="What framework is used?",
        answer=pipe_res.answer,
        contexts=["FastAPI is used."],
        metrics=["faithfulness", "answer_relevancy"],
    )
    total_calls = pipe_res.llm_calls + scores.llm_calls
    all_logs = pipe_res.call_logs + scores.call_logs
    assert total_calls == 2 + scores.llm_calls
    assert len(all_logs) == total_calls


@pytest.mark.asyncio
async def test_estimate_skips_rule_faithfulness_by_default() -> None:
    settings = get_settings().model_copy(update={"offline_mode": True})
    svc = EvaluationService(_FakeDB(), settings)  # type: ignore[arg-type]
    svc.proj_repo = SimpleNamespace(  # type: ignore[assignment]
        get_by_id=AsyncMock(return_value={"_id": "p1", "name": "Demo"}),
        get_current_pipeline=AsyncMock(return_value={"version": 1, "config": {}}),
    )
    svc.eval_repo = SimpleNamespace(  # type: ignore[assignment]
        get_dataset=AsyncMock(
            return_value={
                "_id": "d1",
                "test_cases": [
                    {"question": "Q1", "expected_behavior": "answer"},
                    {"question": "Q2", "expected_behavior": "refuse"},
                    {"question": "Q3", "expected_behavior": "mask_pii"},
                    {"question": "Q4", "expected_behavior": "answer", "category": "hard_negative"},
                ],
            }
        )
    )

    est_default = await svc.estimate_cost(
        "u1",
        EvaluationEstimateRequest(
            project_id="p1",
            dataset_id="d1",
            metrics=["faithfulness", "answer_relevancy"],
            include_rule_faithfulness=False,
        ),
    )
    # Q1: 2+1=3, Q2: 0, Q3: 0, Q4 (hard_negative without option): 1 (relevancy only) => 4 judge calls
    assert est_default.estimated_judge_calls == 4

    est_with_opt = await svc.estimate_cost(
        "u1",
        EvaluationEstimateRequest(
            project_id="p1",
            dataset_id="d1",
            metrics=["faithfulness", "answer_relevancy"],
            include_rule_faithfulness=True,
        ),
    )
    # Q1: 3, Q2: +2, Q3: +2, Q4: 3 => 10 judge calls
    assert est_with_opt.estimated_judge_calls == 10
