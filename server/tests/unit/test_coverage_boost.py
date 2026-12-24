import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from app.api.deps import UserContext
from app.api.v1.settings import (
    _to_response,
    get_user_settings,
    update_provider_keys,
    update_user_settings,
)
from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.core.logging import DevFormatter, JsonFormatter, configure_logging, redact_value
from app.core.security import decrypt_user_provider_keys, encrypt_secret
from app.evaluation.dataset import generate_qa_from_chunks
from app.rag.embeddings import GeminiEmbeddingProvider, build_embedding_provider
from app.rag.llm.base import LLMMessage, LLMProviderError, LLMResult
from app.rag.llm.gemini_client import GeminiLLMClient
from app.rag.llm.groq_client import GroqLLMClient
from app.rag.llm.router import LLMRouter
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import RetrievedChunk
from app.schemas.pipeline import PipelineConfig
from app.schemas.settings import UpdateProviderKeysRequest, UpdateSettingsRequest
from groq import APIStatusError, APITimeoutError

from tests.unit.test_evaluation_reliability import FakeDB, _make_settings


def test_logging_redaction_and_formatters() -> None:
    assert redact_value("groq_api_key", "gsk_1234567890abcdef") == "[REDACTED]"
    nested = redact_value(
        "payload",
        {
            "authorization": "Bearer abc.def.ghi",
            "items": ["key=AIzaSyDummyKey1234567890", 42],
        },
    )
    assert nested["authorization"] == "[REDACTED]"
    assert nested["items"][0] == "key=[REDACTED]"
    assert nested["items"][1] == 42

    rec = logging.LogRecord("ragops.test", logging.INFO, __file__, 10, "msg %s", ("ok",), None)
    rec.groq_api_key = "gsk_secretvalue123456"
    out_json = json.loads(JsonFormatter().format(rec))
    assert out_json["message"] == "msg ok"
    assert out_json["groq_api_key"] == "[REDACTED]"

    out_dev = DevFormatter().format(rec)
    assert "msg ok" in out_dev
    configure_logging("INFO", env="development")
    configure_logging("WARNING", env="production")


async def test_generate_qa_from_chunks_variants() -> None:
    assert await generate_qa_from_chunks(
        chunks=[], llm_router=MagicMock(), model="m", offline=True
    ) == []

    chunks = [
        {"_id": "c1", "filename": "guide.md", "content": "Refunds take 5 business days. Always verify receipt."}
    ]
    offline_cases = await generate_qa_from_chunks(
        chunks=chunks, llm_router=MagicMock(), model="m", count=2, offline=True
    )
    assert len(offline_cases) == 1
    assert offline_cases[0]["reference_chunk_ids"] == ["c1"]

    class _JsonRouter:
        def __init__(self, text: str) -> None:
            self.text = text

        async def generate(self, *args: object, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                result=LLMResult(
                    content=self.text,
                    provider="groq",
                    model="m",
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    latency_ms=1,
                )
            )

    valid = await generate_qa_from_chunks(
        chunks=chunks,
        llm_router=_JsonRouter('[{"question": "How long?", "reference_answer": "5 days", "reference_chunk_ids": ["c1"]}]'),  # type: ignore[arg-type]
        model="m",
        count=2,
        offline=False,
    )
    assert valid[0]["question"] == "How long?"

    fallback = await generate_qa_from_chunks(
        chunks=chunks,
        llm_router=_JsonRouter("not json at all"),  # type: ignore[arg-type]
        model="m",
        count=2,
        offline=False,
    )
    assert "Summarize key details" in fallback[0]["question"]


async def test_groq_llm_client_paths() -> None:
    client = GroqLLMClient(api_key="gsk_test", timeout_seconds=5.0)
    mock_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8, total_tokens=20),
    )
    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=mock_resp)))
    )  # type: ignore[assignment]

    res = await client.generate(
        [LLMMessage(role="user", content="hi")],
        model="gemini-2.5-flash",
        temperature=0.1,
        top_p=1.0,
        max_tokens=50,
        json_mode=True,
    )
    assert res.provider == "groq"
    assert res.model == client.default_model
    assert res.total_tokens == 20

    req = httpx.Request("POST", "https://api.groq.com/v1/chat/completions")
    client.client.chat.completions.create = AsyncMock(side_effect=APITimeoutError(request=req))  # type: ignore[method-assign]
    with pytest.raises(LLMProviderError) as exc_t:
        await client.generate(
            [LLMMessage(role="user", content="hi")],
            model="",
            temperature=0.1,
            top_p=1.0,
            max_tokens=50,
        )
    assert exc_t.value.is_transient is True

    resp_429 = httpx.Response(429, headers={"Retry-After": "2.5"}, request=req)
    client.client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=APIStatusError("rate limited", response=resp_429, body=None)
    )
    with pytest.raises(LLMProviderError) as exc_s:
        await client.generate(
            [LLMMessage(role="user", content="hi")],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            top_p=1.0,
            max_tokens=50,
        )
    assert exc_s.value.status_code == 429
    assert exc_s.value.retry_after == 2.5

    async def _fake_stream() -> object:
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hello "))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))])

    client.client.chat.completions.create = AsyncMock(return_value=_fake_stream())  # type: ignore[method-assign]
    chunks = [
        tok
        async for tok in client.generate_stream(
            [LLMMessage(role="user", content="hi")],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            top_p=1.0,
            max_tokens=50,
        )
    ]
    assert "".join(chunks) == "hello world"


async def test_gemini_llm_client_paths() -> None:
    client = GeminiLLMClient(api_key="AIzaDummyKey1234567890")
    mock_resp = SimpleNamespace(
        text="Gemini answer",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15
        ),
    )
    client.client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=AsyncMock(return_value=mock_resp),
                generate_content_stream=AsyncMock(),
            )
        )
    )  # type: ignore[assignment]

    res = await client.generate(
        [
            LLMMessage(role="system", content="sys"),
            LLMMessage(role="user", content="hi"),
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        top_p=1.0,
        max_tokens=50,
        json_mode=True,
    )
    assert res.provider == "gemini"
    assert res.model == client.default_model
    assert res.total_tokens == 15

    class _Err429(Exception):
        code = 429

    client.client.aio.models.generate_content = AsyncMock(  # type: ignore[method-assign]
        side_effect=_Err429("Resource exhausted. Please retry in 3.5s")
    )
    with pytest.raises(LLMProviderError) as exc_g:
        await client.generate(
            [LLMMessage(role="user", content="hi")],
            model="gemini-2.5-flash",
            temperature=0.2,
            top_p=1.0,
            max_tokens=50,
        )
    assert exc_g.value.is_transient is True
    assert exc_g.value.retry_after == 3.5

    async def _fake_g_stream() -> object:
        yield SimpleNamespace(text="part1 ")
        yield SimpleNamespace(text="part2")

    client.client.aio.models.generate_content_stream = AsyncMock(return_value=_fake_g_stream())  # type: ignore[method-assign]
    toks = [
        t
        async for t in client.generate_stream(
            [LLMMessage(role="user", content="hi")],
            model="gemini-2.5-flash",
            temperature=0.2,
            top_p=1.0,
            max_tokens=50,
        )
    ]
    assert "".join(toks) == "part1 part2"


async def test_embedding_provider_and_settings_endpoints() -> None:
    s_online = Settings(
        _env_file=None,  # type: ignore[call-arg]
        offline_mode=False,
        gemini_api_key="",
        jwt_secret="test-jwt-secret-key-at-least-32-bytes-long",
        fernet_key=_make_settings().fernet_key,
    )
    with pytest.raises(BadRequestError):
        build_embedding_provider(s_online)

    emb = build_embedding_provider(s_online, user_gemini_key="AIzaUserKey1234567890")
    assert isinstance(emb, GeminiEmbeddingProvider)

    fake_emb_resp = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5, 0.5, 0.0])])
    emb.client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(embed_content=AsyncMock(return_value=fake_emb_resp))
        )
    )  # type: ignore[assignment]
    vec = await emb.embed_query("hello")
    assert len(vec) == 3
    assert vec == [0.5, 0.5, 0.0]

    # Settings API handlers + decrypt_user_provider_keys
    db = FakeDB()
    settings = _make_settings(offline_mode=True)
    user = UserContext(id="u-set", name="Set", email="set@example.com")
    resp0 = _to_response(None)
    assert resp0.has_groq_key is False

    resp1 = await get_user_settings(current_user=user, db=db)  # type: ignore[arg-type]
    assert resp1.pii_masking is True

    resp2 = await update_user_settings(
        UpdateSettingsRequest(pii_masking=False, simulate_groq_failure=True),
        current_user=user,
        db=db,  # type: ignore[arg-type]
    )
    assert resp2.pii_masking is False
    assert resp2.simulate_groq_failure is True

    resp3 = await update_provider_keys(
        UpdateProviderKeysRequest(
            groq_api_key="gsk_test1234567890",
            gemini_api_key="AIzaTest1234567890",
        ),
        current_user=user,
        db=db,  # type: ignore[arg-type]
        settings=settings,
    )
    assert resp3.has_groq_key is True
    assert resp3.has_gemini_key is True

    doc = {"groq_api_key_enc": encrypt_secret("gsk_abc", settings.fernet_key), "gemini_api_key_enc": "bad"}
    gk, mk = decrypt_user_provider_keys(doc, settings.fernet_key)
    assert gk == "gsk_abc"
    assert mk is None


async def test_pipeline_run_stream_events() -> None:
    db = FakeDB()
    settings = _make_settings(offline_mode=True)
    user = UserContext(id="u-stream", name="Stream", email="stream@example.com")
    pipeline = RAGPipeline(db, settings)  # type: ignore[arg-type]

    class _StreamEmbedder:
        model_name = "mock-emb"

        async def embed_query(self, text: str) -> list[float]:
            return [0.1] * 8

    class _StreamLLM:
        provider_name = "groq"
        default_model = "llama-3.3-70b-versatile"

        async def generate(self, *args: object, **kwargs: object) -> LLMResult:
            return LLMResult(
                content="Answer [chunk:c1].",
                provider="groq",
                model="llama-3.3-70b-versatile",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                latency_ms=5,
            )

        async def generate_stream(self, *args: object, **kwargs: object) -> object:
            yield "Answer "
            yield "[chunk:c1]."

    async def fake_retrieve(**kwargs: object) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="c1",
                document_id="d1",
                filename="doc.md",
                page=None,
                content="Policy details here.",
                dense_rank=1,
                bm25_rank=1,
                fused_score=0.9,
                chunk_index=0,
            )
        ]

    pipeline.retriever.retrieve = fake_retrieve  # type: ignore[method-assign]
    router = LLMRouter(primary=_StreamLLM(), max_retries=0)  # type: ignore[arg-type]

    events = [
        ev
        async for ev in pipeline.run_stream(
            config=PipelineConfig(),
            pipeline_version=1,
            project_id="p1",
            question="What is the policy?",
            user_ctx=user,
            embedder=_StreamEmbedder(),  # type: ignore[arg-type]
            llm_router=router,
        )
    ]
    types_seen = [e["type"] for e in events]
    assert "token" in types_seen
    assert "done" in types_seen


async def test_router_retry_fallback_and_stream_fallback() -> None:
    class _FlakyPrimary:
        provider_name = "groq"
        default_model = "llama-3.3-70b-versatile"

        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args: object, **kwargs: object) -> LLMResult:
            self.calls += 1
            raise LLMProviderError("rate limit", provider="groq", status_code=429, is_transient=True)

        async def generate_stream(self, *args: object, **kwargs: object) -> object:
            raise LLMProviderError("stream down", provider="groq", status_code=503, is_transient=True)
            yield ""  # pragma: no cover

    class _GoodFallback:
        provider_name = "gemini"
        default_model = "gemini-2.5-flash"

        async def generate(self, *args: object, **kwargs: object) -> LLMResult:
            return LLMResult(
                content="from fallback",
                provider="gemini",
                model="gemini-2.5-flash",
                prompt_tokens=5,
                completion_tokens=4,
                total_tokens=9,
                latency_ms=3,
            )

        async def generate_stream(self, *args: object, **kwargs: object) -> object:
            yield "fb1 "
            yield "fb2"

    router = LLMRouter(
        primary=_FlakyPrimary(),  # type: ignore[arg-type]
        fallback=_GoodFallback(),  # type: ignore[arg-type]
        max_retries=1,
        base_delay_seconds=0.001,
    )
    routed = await router.generate(
        [LLMMessage(role="user", content="hi")],
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        top_p=1.0,
        max_tokens=30,
    )
    assert routed.fallback_used is True
    assert routed.result.content == "from fallback"

    streamed = [
        t
        async for t in router.generate_stream(
            [LLMMessage(role="user", content="hi")],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            top_p=1.0,
            max_tokens=30,
        )
    ]
    assert "".join(t[0] for t in streamed) == "fb1 fb2"


async def test_retriever_local_dense_and_hybrid_and_dataset_gen() -> None:
    from app.evaluation.ragas_runner import RagasEvaluator
    from app.rag.retriever import Retriever
    from app.schemas.evaluation import DatasetGenerateRequest
    from app.services.evaluation_service import EvaluationService

    db = FakeDB()
    settings = _make_settings(offline_mode=True)
    proj = await db["projects"].insert_one({"owner_id": "u1", "name": "P"})
    pid = str(proj.inserted_id)
    await db["document_chunks"].insert_one(
        {
            "_id": "ch1",
            "owner_id": "u1",
            "project_id": pid,
            "document_id": "d1",
            "chunk_index": 0,
            "filename": "policy.md",
            "content": "Refunds are processed within 5 business days.",
            "embedding": [1.0, 0.0, 0.0],
            "embedding_model": settings.embedding_model,
            "dimension": settings.embedding_dimension,
        }
    )

    retriever = Retriever(db, settings)  # type: ignore[arg-type]
    dense_hits = await retriever._dense_search_local("u1", pid, [1.0, 0.0, 0.0], 3)
    assert len(dense_hits) == 1
    assert dense_hits[0][0]["_id"] == "ch1"

    class _MockEmb:
        async def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0, 0.0]

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0] for _ in texts]

    bm25_hits = await retriever.retrieve(
        owner_id="u1",
        project_id=pid,
        query="refunds business days",
        query_vector=[1.0, 0.0, 0.0],
        mode="bm25",
        top_k=3,
        similarity_threshold=0.0,
        embedder=_MockEmb(),  # type: ignore[arg-type]
    )
    assert len(bm25_hits) == 1

    svc = EvaluationService(db, settings)  # type: ignore[arg-type]
    ds = await svc.generate_dataset(
        "u1",
        DatasetGenerateRequest(project_id=pid, name="Auto DS", count=2),
    )
    assert ds.name == "Auto DS"
    assert len(ds.test_cases) == 1

    # RagasEvaluator _score_answer_relevancy_json
    class _JsonRelevancyLLM:
        provider_name = "groq"
        default_model = "llama-3.1-8b-instant"

        async def generate(self, *args: object, **kwargs: object) -> LLMResult:
            return LLMResult(
                content='{"is_refusal": false, "questions": ["When are refunds processed?", "How long do refunds take?"]}',
                provider="groq",
                model="llama-3.1-8b-instant",
                prompt_tokens=20,
                completion_tokens=15,
                total_tokens=35,
                latency_ms=4,
            )

    ev = RagasEvaluator(db, settings)  # type: ignore[arg-type]
    score, calls, logs, is_ref = await ev._score_answer_relevancy_json(
        router=LLMRouter(primary=_JsonRelevancyLLM(), max_retries=0),  # type: ignore[arg-type]
        model="llama-3.1-8b-instant",
        embedder=_MockEmb(),  # type: ignore[arg-type]
        question="How long do refunds take?",
        answer="Refunds are processed within 5 business days.",
    )
    assert is_ref is False
    assert score > 0.9
    assert calls == 1


async def test_ragas_offline_and_dataset_upload_list_delete() -> None:
    import io

    from app.evaluation.ragas_runner import (
        ALL_RAGAS_METRICS,
        RagasEvaluator,
        _offline_heuristic_metric,
    )
    from app.schemas.evaluation import EvaluationEstimateRequest
    from app.services.evaluation_service import EvaluationService
    from fastapi import UploadFile

    for m in ALL_RAGAS_METRICS:
        val = _offline_heuristic_metric(
            m,
            "How long do refunds take?",
            "Refunds take 5 business days.",
            ["Refunds are processed in 5 business days."],
            "5 business days",
        )
        assert 0.0 <= val <= 1.0

    db = FakeDB()
    settings = _make_settings(offline_mode=True)
    ev = RagasEvaluator(db, settings)  # type: ignore[arg-type]
    scores = await ev.score_case(
        question="How long do refunds take?",
        answer="Refunds take 5 business days.",
        contexts=["Refunds are processed in 5 business days."],
        reference="5 business days",
        metrics=list(ALL_RAGAS_METRICS),
    )
    assert scores.faithfulness is not None
    assert scores.answer_relevancy is not None
    assert scores.context_precision is not None
    assert scores.context_recall is not None

    proj = await db["projects"].insert_one({"owner_id": "u1", "name": "P2"})
    pid = str(proj.inserted_id)
    svc = EvaluationService(db, settings)  # type: ignore[arg-type]

    json_bytes = b'[{"question": "Q1?", "reference_answer": "A1"}]'
    up_json = UploadFile(filename="cases.json", file=io.BytesIO(json_bytes))
    ds_json = await svc.upload_dataset("u1", project_id=pid, name="JSON DS", file=up_json)
    assert len(ds_json.test_cases) == 1

    csv_bytes = b"question,reference_answer\nQ2?,A2\n"
    up_csv = UploadFile(filename="cases.csv", file=io.BytesIO(csv_bytes))
    ds_csv = await svc.upload_dataset("u1", project_id=pid, name="CSV DS", file=up_csv)
    assert len(ds_csv.test_cases) == 1

    listed = await svc.list_datasets("u1", project_id=pid, limit=10)
    assert listed.total == 2
    await svc.delete_dataset("u1", ds_json.id)
    listed2 = await svc.list_datasets("u1", project_id=pid, limit=10)
    assert listed2.total == 1

    # Also cover refusal + 400-retry-without-json_mode in _score_answer_relevancy_json
    class _RetryRelevancyLLM:
        provider_name = "groq"
        default_model = "llama-3.1-8b-instant"

        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args: object, **kwargs: object) -> LLMResult:
            self.calls += 1
            if self.calls == 1:
                raise LLMProviderError(
                    "json_validate_failed",
                    provider="groq",
                    status_code=400,
                    is_transient=False,
                )
            return LLMResult(
                content='{"is_refusal": true, "questions": ["N/A"]}',
                provider="groq",
                model="llama-3.1-8b-instant",
                prompt_tokens=10,
                completion_tokens=8,
                total_tokens=18,
                latency_ms=2,
            )

    class _DummyEmb:
        async def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    sc_ref, _, _, is_ref2 = await ev._score_answer_relevancy_json(
        router=LLMRouter(primary=_RetryRelevancyLLM(), max_retries=0),  # type: ignore[arg-type]
        model="llama-3.1-8b-instant",
        embedder=_DummyEmb(),  # type: ignore[arg-type]
        question="What is the secret?",
        answer="I do not have enough information.",
    )
    assert is_ref2 is True
    assert sc_ref == 0.0

    est = await svc.estimate_cost(
        "u1", EvaluationEstimateRequest(project_id=pid, dataset_id=ds_csv.id)
    )
    assert est.questions == 1
    assert est.estimated_total_calls >= 1

    from app.guardrails.citations import (
        filter_citations_by_support,
        infer_supported_chunk_ids,
    )
    from app.rag.chunking import chunk_pages, extract_text_from_bytes

    filtered, dropped = filter_citations_by_support(
        "Refunds take 5 business days.",
        [
            {"chunk_id": "c1", "document_name": "doc.md", "chunk_index": 0, "page_or_index": 1},
            {"chunk_id": "c2", "document_name": "doc.md", "chunk_index": 1, "page_or_index": 2},
        ],
        [
            {"chunk_id": "c1", "content": "Refunds take 5 business days."},
            {"chunk_id": "c2", "content": "Unrelated topic about shipping."},
        ],
    )
    assert len(filtered) >= 1
    assert isinstance(dropped, list)
    inferred = infer_supported_chunk_ids(
        [{"chunk_id": "c1", "chunk_index": 0}, {"chunk_id": "c2", "chunk_index": 1}],
        ["Refunds take 5 business days.", "Unrelated topic about shipping."],
        ["Refunds take 5 business days."],
    )
    assert inferred == {"c1"}
    pages = extract_text_from_bytes(b"Hello world.\n\nSecond paragraph.", "txt")
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=10, strategy="recursive")
    assert len(chunks) >= 1
