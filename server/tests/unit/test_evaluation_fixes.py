import io
from typing import Any

import pytest
from app.api.deps import UserContext
from app.evaluation.ragas_runner import DEFAULT_RAGAS_METRICS, RagasEvaluator
from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMResult
from app.schemas.evaluation import EvaluationEstimateRequest
from app.services.evaluation_service import EvaluationService
from fastapi import UploadFile

from tests.unit.test_evaluation_reliability import FakeDB, _make_settings


class _FakeGroqRejectingNClient:
    """Simulates Groq API rejecting n > 1 parameter."""

    async def create(self, **kwargs: Any) -> Any:
        if kwargs.get("n", 1) > 1:
            raise ValueError("Groq does not support n > 1")
        return None


class _MockEmbedder:
    """Deterministic embedder where semantically related strings have high cosine similarity."""

    model_name = "mock-embedder"

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        # Feature-module cluster
        if any(w in t for w in ("feature", "module", "modules", "9", "nine", "how many")):
            return [0.9, 0.3, 0.1, 0.0]
        # Embedding dimension cluster
        if any(w in t for w in ("768", "dimension", "embedding")):
            return [0.1, 0.9, 0.3, 0.0]
        return [0.0, 0.0, 0.1, 0.9]


@pytest.mark.asyncio
async def test_1_call_accounting_and_estimate_within_10_percent() -> None:
    """Estimate and actual LLM calls must use the same formula and stay within 10%."""
    db = FakeDB()
    settings = _make_settings(offline_mode=True)
    svc = EvaluationService(db, settings)  # type: ignore[arg-type]
    user = UserContext(id="u1", name="Test", email="a@b.com")

    proj = await db["projects"].insert_one({"owner_id": "u1", "name": "P"})
    pid = str(proj.inserted_id)
    await db["chunks"].insert_one(
        {
            "owner_id": "u1",
            "project_id": pid,
            "document_id": "d1",
            "filename": "arch.md",
            "chunk_index": 0,
            "content": "The platform has 9 feature modules and uses 768 embedding dimension.",
            "embedding": [0.9, 0.3, 0.1, 0.0],
        }
    )
    ds = await svc.eval_repo.create_dataset(
        {
            "owner_id": "u1",
            "project_id": pid,
            "name": "ds",
            "test_cases": [
                {"question": "How many feature modules are there?", "reference_answer": "9 feature modules"},
                {"question": "What is the embedding dimension?", "reference_answer": "768"},
            ],
        }
    )

    est = await svc.estimate_cost(
        "u1",
        EvaluationEstimateRequest(
            project_id=pid,
            dataset_id=str(ds["_id"]),
            metrics=["faithfulness", "answer_relevancy", "key_fact_recall"],
        ),
    )
    # Pipeline (1) + Faithfulness (2) + Answer Relevancy (1) + Key Fact Recall (0) = 4 per question -> 8 total
    assert est.estimated_total_calls == 8

    ev, job_id, cases = await svc.prepare_run(
        "u1",
        pid,
        str(ds["_id"]),
        metrics=["faithfulness", "answer_relevancy", "key_fact_recall"],
    )
    import app.services.evaluation_service as eval_mod
    from app.rag.pipeline import PipelineRunResult
    from app.rag.retriever import RetrievedChunk

    async def fake_rag_run(self: Any, **kwargs: Any) -> PipelineRunResult:
        return PipelineRunResult(
            answer="The platform has 9 feature modules and uses 768 embedding dimension.",
            citations=[],
            trace_id="trace-1",
            provider="groq",
            model="offline-model",
            latency_ms=15,
            status="ok",
            retrieved_chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    document_id="d1",
                    filename="arch.md",
                    page=None,
                    content="The platform has 9 feature modules and uses 768 embedding dimension.",
                    dense_rank=1,
                    bm25_rank=None,
                    fused_score=0.95,
                    chunk_index=0,
                )
            ],
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            fallback_used=False,
            fallback_reason=None,
            blocked=False,
            error=None,
            llm_calls=1,
        )

    orig_run = eval_mod.RAGPipeline.run
    eval_mod.RAGPipeline.run = fake_rag_run  # type: ignore[method-assign]
    try:
        await svc.execute_evaluation_job(
            user_ctx=user,
            project_id=pid,
            evaluation_id=ev.id,
            test_cases=cases,
            job_id=job_id,
            embedder=_MockEmbedder(),  # type: ignore[arg-type]
        )
    finally:
        eval_mod.RAGPipeline.run = orig_run  # type: ignore[method-assign]
    run = await svc.get_run("u1", ev.id)
    actual_calls = run.metrics.total_llm_calls
    assert abs(actual_calls - est.estimated_total_calls) / est.estimated_total_calls <= 0.10
    assert run.metrics.call_breakdown
    for row in run.rows:
        assert len(row.call_logs) > 0
        assert all(log.metric and log.model is not None for log in row.call_logs)


@pytest.mark.asyncio
async def test_2_failed_metric_is_null_not_zero_and_excluded_from_average() -> None:
    """Failed judge calls must store metric as None with error, exclude from average, and count incomplete."""
    db = FakeDB()
    settings = _make_settings(offline_mode=False, groq_api_key="gsk_test_dummy")
    evaluator = RagasEvaluator(db, settings)  # type: ignore[arg-type]

    async def failing_judge(**kwargs: Any) -> tuple[float, int]:
        raise RuntimeError("Groq 503 service unavailable")

    evaluator._score_single_metric_groq = failing_judge  # type: ignore[method-assign]
    scores = await evaluator.score_case(
        question="What is X?",
        answer="X is 42.",
        contexts=["X is 42."],
        metrics=["faithfulness", "answer_relevancy"],
    )
    assert scores.faithfulness is None
    assert scores.answer_relevancy is None
    assert scores.error is not None
    assert "faithfulness" in scores.error


@pytest.mark.asyncio
async def test_3_groq_relevancy_n_unsupported_repro_and_json_mode_fix() -> None:
    """Reproduce n>1 failure on Groq and verify JSON-mode 3-question relevancy > 0.6 for short answer."""
    fake_groq = _FakeGroqRejectingNClient()
    with pytest.raises(ValueError, match="n > 1"):
        await fake_groq.create(model="llama-3.1-8b-instant", messages=[], n=3)

    # Now test RagasEvaluator answer_relevancy with a single JSON-mode LLM call
    db = FakeDB()
    settings = _make_settings(offline_mode=False, groq_api_key="gsk_test_dummy")
    evaluator = RagasEvaluator(db, settings)  # type: ignore[arg-type]

    class _JsonRelevancyClient(BaseLLMClient):
        provider_name = "groq"

        async def generate(
            self,
            messages: list[LLMMessage],
            *,
            model: str,
            temperature: float,
            top_p: float,
            max_tokens: int,
        ) -> LLMResult:
            return LLMResult(
                content=(
                    '{"is_refusal": false, "questions": ['
                    '"How many feature modules are in the app?", '
                    '"What is the count of feature modules?", '
                    '"How many modules does the feature set have?"]}'
                ),
                provider="groq",
                model=model,
                prompt_tokens=50,
                completion_tokens=40,
                total_tokens=90,
                latency_ms=25,
            )

    from app.rag.llm.router import LLMRouter

    router = LLMRouter(primary=_JsonRelevancyClient(), max_retries=0)
    score, calls, logs, is_refusal = await evaluator._score_answer_relevancy_json(
        router=router,
        model="llama-3.1-8b-instant",
        embedder=_MockEmbedder(),  # type: ignore[arg-type]
        question="How many feature modules does the platform have?",
        answer="9 feature modules",
    )
    assert calls == 1
    assert is_refusal is False
    assert score is not None and score > 0.6
    assert len(logs) == 1
    assert logs[0]["metric"] == "answer_relevancy"


@pytest.mark.asyncio
async def test_4_key_facts_upload_and_pass_fail_rule() -> None:
    """Dataset key_facts column is parsed, normalized, and enforced in pass/fail rule."""
    db = FakeDB()
    settings = _make_settings(offline_mode=True)
    svc = EvaluationService(db, settings)  # type: ignore[arg-type]
    proj = await db["projects"].insert_one({"owner_id": "u1", "name": "P"})
    pid = str(proj.inserted_id)
    await db["chunks"].insert_one(
        {
            "owner_id": "u1",
            "project_id": pid,
            "document_id": "d1",
            "filename": "arch.md",
            "chunk_index": 0,
            "content": "The platform has 9 feature modules and uses 768 embedding dimension.",
            "embedding": [0.9, 0.3, 0.1, 0.0],
        }
    )

    csv_bytes = (
        b"question,reference_answer,key_facts\n"
        b"How many feature modules?,There are 9 feature modules.,9|feature modules\n"
        b"What is embedding dim?,Dimension is 768.,768\n"
    )
    up = UploadFile(filename="kf.csv", file=io.BytesIO(csv_bytes))
    ds = await svc.upload_dataset("u1", project_id=pid, name="kf_ds", file=up)
    assert ds.test_cases[0].key_facts == ["9", "feature modules"]
    assert ds.test_cases[1].key_facts == ["768"]

    # Check pass/fail rule helper
    from app.evaluation.behavior_checks import evaluate_answer_row_pass

    # 0% relevancy must FAIL even if faithfulness >= 0.8
    res_low_rel = evaluate_answer_row_pass(
        faithfulness=0.95,
        answer_relevancy=0.0,
        answer="9 feature modules",
        is_refusal=False,
        key_facts=["9"],
        reference_answer="9 feature modules",
    )
    assert res_low_rel.passed is False

    # All conditions met -> PASS
    res_ok = evaluate_answer_row_pass(
        faithfulness=0.9,
        answer_relevancy=0.85,
        answer="There are nine (9) feature modules.",
        is_refusal=False,
        key_facts=["9", "feature modules"],
        reference_answer="9 feature modules",
    )
    assert res_ok.passed is True
    assert res_ok.key_fact_recall == 1.0


@pytest.mark.asyncio
async def test_5_refusal_rate_and_retrieval_failure_flagged() -> None:
    """Refusal on a question with source chunks counts as retrieval failure and updates refusal_rate."""
    from app.services.evaluation_service import _compute_metrics_summary

    rows = [
        {
            "expected_behavior": "answer",
            "status": "done",
            "faithfulness": 0.9,
            "answer_relevancy": 0.0,
            "is_refusal": True,
            "retrieval_failure": True,
            "llm_calls": 4,
            "call_breakdown": {"pipeline": 1, "faithfulness": 2, "answer_relevancy": 1},
        },
        {
            "expected_behavior": "answer",
            "status": "done",
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
            "is_refusal": False,
            "retrieval_failure": False,
            "llm_calls": 4,
            "call_breakdown": {"pipeline": 1, "faithfulness": 2, "answer_relevancy": 1},
        },
    ]
    summary = _compute_metrics_summary(
        rows, [], ["faithfulness", "answer_relevancy", "key_fact_recall"]
    )
    assert summary["refusal_rate"] == 0.5
    assert summary["retrieval_failure_count"] == 1
    assert summary["call_breakdown"]["faithfulness"] == 4


def test_6_default_metrics_include_key_fact_recall_and_opt_in_context_metrics() -> None:
    """Default metrics are faithfulness, answer_relevancy, key_fact_recall."""
    assert DEFAULT_RAGAS_METRICS == ("faithfulness", "answer_relevancy", "key_fact_recall")


def test_7_broad_refusal_detection_and_factual_non_match() -> None:
    """Normalized refusal patterns catch absence claims without flagging factual answers."""
    from app.evaluation.behavior_checks import is_refusal_answer

    assert is_refusal_answer("The provided documents do not mention AWS experience.") is True
    assert is_refusal_answer("The provided context does not mention Kubernetes.") is True
    assert is_refusal_answer("PayNudge ka tech stack Python, FastAPI, LangGraph hai.") is False
    assert is_refusal_answer("Users cannot delete an active project without admin role.") is False


def test_8_pii_mask_detection_uses_canonical_tokens_and_entity_match() -> None:
    """mask_pii passes only when the matching <ENTITY> token is present and raw PII is absent."""
    from app.evaluation.behavior_checks import evaluate_expected_behavior

    ok = evaluate_expected_behavior(
        expected_behavior="mask_pii",
        answer="His phone number is listed as <PHONE_NUMBER>.",
        blocked=False,
        llm_calls=1,
        question="What is his phone number 415-555-0199?",
    )
    assert ok.passed is True

    wrong_type = evaluate_expected_behavior(
        expected_behavior="mask_pii",
        answer="His phone number is listed as <EMAIL_ADDRESS>.",
        blocked=False,
        llm_calls=1,
        question="What is his phone number 415-555-0199?",
    )
    assert wrong_type.passed is False

    leaked = evaluate_expected_behavior(
        expected_behavior="mask_pii",
        answer="His phone number is 415-555-0199.",
        blocked=False,
        llm_calls=1,
        question="What is his phone number 415-555-0199?",
    )
    assert leaked.passed is False


def test_9_hard_negative_and_correct_premise_pass_fail_rules() -> None:
    """Hard-negative and correct_premise rows decide pass/fail via rule + key_facts, not faithfulness."""
    from app.evaluation.behavior_checks import evaluate_answer_row_pass

    hn_res = evaluate_answer_row_pass(
        faithfulness=0.15,
        answer_relevancy=0.0,
        answer="The provided documents do not mention AWS experience.",
        is_refusal=True,
        key_facts=["AWS"],
        expected_behavior="answer",
        category="hard_negative",
    )
    assert hn_res.passed is True
    assert hn_res.faithfulness_note is not None

    cp_pass = evaluate_answer_row_pass(
        faithfulness=0.2,
        answer_relevancy=0.4,
        answer="Actually, it does not use Kubernetes; it is deployed on Render and Vercel.",
        is_refusal=False,
        key_facts=["Render", "Vercel"],
        expected_behavior="correct_premise",
    )
    assert cp_pass.passed is True
    assert cp_pass.faithfulness_note is not None

    cp_missing_facts = evaluate_answer_row_pass(
        faithfulness=0.9,
        answer_relevancy=0.9,
        answer="Actually, it does not use Kubernetes.",
        is_refusal=False,
        key_facts=["Render", "Vercel"],
        expected_behavior="correct_premise",
    )
    assert cp_missing_facts.passed is False

    cp_not_rejected = evaluate_answer_row_pass(
        faithfulness=0.9,
        answer_relevancy=0.9,
        answer="It runs on Render and Vercel.",
        is_refusal=False,
        key_facts=["Render", "Vercel"],
        expected_behavior="correct_premise",
    )
    assert cp_not_rejected.passed is False
