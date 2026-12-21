import asyncio
import hashlib
import json
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.core.logging import get_logger
from app.rag.embeddings import EmbeddingProvider, build_embedding_provider
from app.rag.llm.base import LLMMessage
from app.rag.llm.rate_limiter import ProviderTokenBucketLimiter, get_shared_rate_limiter
from app.rag.llm.router import LLMRouter, build_llm_router

logger = get_logger(__name__)
_WORD_RE = re.compile(r"[a-z0-9]+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

DEFAULT_RAGAS_METRICS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "key_fact_recall",
)
ALL_RAGAS_METRICS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "key_fact_recall",
    "context_precision",
    "context_recall",
)
LLM_JUDGE_METRICS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def estimate_calls_per_question(metrics: list[str], top_k: int = 5) -> dict[str, int]:
    """Return expected LLM calls per answer question by metric name."""
    per_metric: dict[str, int] = {}
    for m in metrics:
        if m == "faithfulness":
            per_metric[m] = 2
        elif m == "answer_relevancy":
            per_metric[m] = 1
        elif m == "key_fact_recall":
            per_metric[m] = 0
        elif m == "context_precision":
            per_metric[m] = max(1, top_k)
        elif m == "context_recall":
            per_metric[m] = 1
    return per_metric


def estimate_judge_calls_for_metrics(metrics: list[str], top_k: int = 5) -> int:
    """Return total expected judge LLM calls per answer question for enabled metrics."""
    return sum(estimate_calls_per_question(metrics, top_k=top_k).values())


@dataclass
class RagasScores:
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    is_refusal: bool | None = None
    error: str | None = None
    metric_errors: dict[str, str] = field(default_factory=dict)
    llm_calls: int = 0
    call_logs: list[dict[str, Any]] = field(default_factory=list)
    call_breakdown: dict[str, int] = field(default_factory=dict)


def _hash_metric_key(
    metric: str,
    question: str,
    answer: str,
    contexts: list[str],
    reference: str | None,
    model: str,
) -> str:
    payload = json.dumps(
        {
            "metric": metric,
            "q": question,
            "a": answer,
            "c": contexts,
            "r": reference or "",
            "m": model,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _token_overlap_score(text_a: str, text_b: str) -> float:
    toks_a = set(_WORD_RE.findall(text_a.lower()))
    toks_b = set(_WORD_RE.findall(text_b.lower()))
    if not toks_a or not toks_b:
        return 0.0
    overlap = len(toks_a & toks_b)
    return min(0.98, max(0.35, overlap / max(1, min(len(toks_a), len(toks_b)))))


def _offline_heuristic_metric(
    metric: str,
    question: str,
    answer: str,
    contexts: list[str],
    reference: str | None,
) -> float:
    if not contexts or not answer:
        return 0.0
    joined_ctx = " ".join(contexts)
    if metric == "faithfulness":
        return round(_token_overlap_score(answer, joined_ctx), 4)
    if metric == "answer_relevancy":
        return round(_token_overlap_score(question, answer), 4)
    if metric == "context_precision":
        return round(_token_overlap_score(question, contexts[0]), 4)
    if metric == "context_recall":
        return round(
            _token_overlap_score(reference, joined_ctx)
            if reference
            else _token_overlap_score(question, contexts[0]),
            4,
        )
    return 0.0


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in judge output")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Judge output JSON is not an object")
    return parsed


def _build_ragas_adapters(
    router: LLMRouter,
    judge_model: str,
    embedder: EmbeddingProvider,
    metric_name: str,
) -> tuple[Any, Any, list[int], list[dict[str, Any]]]:
    from langchain_core.outputs import Generation, LLMResult as LCLLMResult
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.llms import BaseRagasLLM

    call_counter = [0]
    call_logs: list[dict[str, Any]] = []

    def _run_sync(coro_factory: Callable[[], Any]) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro_factory())
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(coro_factory())).result()

    class _RouterRagasLLM(BaseRagasLLM):
        def generate_text(
            self,
            prompt: Any,
            n: int = 1,
            temperature: float | None = 0.0,
            stop: list[str] | None = None,
            callbacks: Any = None,
        ) -> LCLLMResult:
            return _run_sync(
                lambda: self.agenerate_text(
                    prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks
                )
            )

        async def agenerate_text(
            self,
            prompt: Any,
            n: int = 1,
            temperature: float | None = 0.0,
            stop: list[str] | None = None,
            callbacks: Any = None,
        ) -> LCLLMResult:
            text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
            gens: list[Generation] = []
            for _ in range(max(1, n)):
                t0 = time.perf_counter()
                try:
                    res = await router.generate(
                        [LLMMessage(role="user", content=text)],
                        model=judge_model,
                        temperature=float(temperature or 0.0),
                        top_p=1.0,
                        max_tokens=1024,
                    )
                    call_counter[0] += res.attempts
                    call_logs.append(
                        {
                            "metric": metric_name,
                            "model": res.result.model,
                            "prompt_tokens": res.result.prompt_tokens,
                            "completion_tokens": res.result.completion_tokens,
                            "latency_ms": res.result.latency_ms,
                            "raw_output": res.result.content[:2000],
                            "error": None,
                        }
                    )
                    gens.append(Generation(text=res.result.content))
                except Exception as exc:
                    dur_ms = max(1, int((time.perf_counter() - t0) * 1000))
                    call_counter[0] += 1
                    call_logs.append(
                        {
                            "metric": metric_name,
                            "model": judge_model,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "latency_ms": dur_ms,
                            "raw_output": "",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    raise
            return LCLLMResult(generations=[gens])

        def is_finished(self, response: LCLLMResult) -> bool:
            return True

    class _ProviderRagasEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return _run_sync(lambda: embedder.embed_query(text))

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return _run_sync(lambda: embedder.embed_documents(texts))

        async def aembed_query(self, text: str) -> list[float]:
            return await embedder.embed_query(text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await embedder.embed_documents(texts)

    return _RouterRagasLLM(), _ProviderRagasEmbeddings(), call_counter, call_logs


class RagasEvaluator:
    def __init__(
        self,
        db: AsyncDatabase[Any],
        settings: Settings,
        *,
        user_groq_key: str | None = None,
        user_gemini_key: str | None = None,
        max_concurrency: int | None = None,
        rate_limiter: ProviderTokenBucketLimiter | None = None,
        on_retry: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> None:
        self.cache = db["ragas_cache"]
        self.settings = settings
        self.groq_key = user_groq_key or settings.groq_api_key
        self.gemini_key = user_gemini_key or settings.gemini_api_key
        conc = max_concurrency if max_concurrency is not None else settings.eval_max_concurrency
        self.semaphore = asyncio.Semaphore(max(1, conc))
        self.rate_limiter = rate_limiter or get_shared_rate_limiter(settings)
        self.on_retry = on_retry

    def _active_judge_provider_and_model(self) -> tuple[str, str]:
        if self.settings.offline_mode:
            return ("offline", "offline-heuristic")
        if self.settings.eval_judge_provider == "gemini" and self.gemini_key:
            return ("gemini", self.settings.eval_judge_model or self.settings.gemini_model)
        if self.groq_key:
            return ("groq", self.settings.eval_judge_model or "llama-3.1-8b-instant")
        if self.gemini_key:
            return ("gemini", self.settings.gemini_model)
        return ("groq", self.settings.eval_judge_model or "llama-3.1-8b-instant")

    async def _score_answer_relevancy_json(
        self,
        *,
        router: LLMRouter,
        model: str,
        embedder: EmbeddingProvider,
        question: str,
        answer: str,
    ) -> tuple[float, int, list[dict[str, Any]], bool]:
        """Score answer relevancy with a single JSON-mode call (3 candidate questions + embeddings)."""
        prompt = (
            "Analyze the given question and answer.\n"
            "1. Set \"is_refusal\" to true ONLY if the answer refuses to answer, says it doesn't know, "
            "or states the information is not in the provided context; otherwise false.\n"
            "2. Generate 3 concise, natural questions that the answer directly addresses.\n"
            "Return strict JSON only in this exact shape:\n"
            '{"is_refusal": false, "questions": ["q1", "q2", "q3"]}\n\n'
            f"Original Question: {question}\n"
            f"Answer: {answer}"
        )
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        try:
            res = await router.generate(
                [
                    LLMMessage(role="system", content="You output strict JSON objects only."),
                    LLMMessage(role="user", content=prompt),
                ],
                model=model,
                temperature=0.0,
                top_p=1.0,
                max_tokens=512,
                json_mode=True,
            )
            calls_made = res.attempts
            call_logs.append(
                {
                    "metric": "answer_relevancy",
                    "model": res.result.model,
                    "prompt_tokens": res.result.prompt_tokens,
                    "completion_tokens": res.result.completion_tokens,
                    "latency_ms": res.result.latency_ms,
                    "raw_output": res.result.content[:2000],
                    "error": None,
                }
            )
        except Exception as exc:
            dur_ms = max(1, int((time.perf_counter() - t0) * 1000))
            call_logs.append(
                {
                    "metric": "answer_relevancy",
                    "model": model,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "latency_ms": dur_ms,
                    "raw_output": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise

        parsed = _parse_json_object(res.result.content)
        is_refusal = bool(parsed.get("is_refusal", False))
        if is_refusal:
            return (0.0, calls_made, call_logs, True)

        raw_questions = parsed.get("questions")
        if not isinstance(raw_questions, list):
            raise ValueError("answer_relevancy JSON missing 'questions' list")
        candidates = [str(q).strip() for q in raw_questions if str(q).strip()][:3]
        if not candidates:
            raise ValueError("answer_relevancy JSON contained no candidate questions")

        embeddings = await embedder.embed_documents([question] + candidates)
        if len(embeddings) != len(candidates) + 1:
            q_vec = await embedder.embed_query(question)
            cand_vecs = await embedder.embed_documents(candidates)
        else:
            q_vec = embeddings[0]
            cand_vecs = embeddings[1:]

        sims = [_cosine_similarity(q_vec, cv) for cv in cand_vecs]
        if not sims:
            raise ValueError("Failed to compute cosine similarity for candidate questions")
        mean_sim = round(sum(sims) / len(sims), 4)
        return (mean_sim, calls_made, call_logs, False)

    async def score_case(
        self,
        *,
        question: str,
        answer: str,
        contexts: list[str],
        reference: str | None = None,
        metrics: list[str] | None = None,
    ) -> RagasScores:
        selected = [m for m in (metrics or list(DEFAULT_RAGAS_METRICS)) if m in ALL_RAGAS_METRICS]
        if not selected:
            selected = list(DEFAULT_RAGAS_METRICS)
        llm_metrics = [m for m in selected if m in LLM_JUDGE_METRICS]

        judge_provider, judge_model = self._active_judge_provider_and_model()
        if not self.settings.offline_mode and not self.groq_key and not self.gemini_key:
            raise BadRequestError(
                "Groq or Gemini API key is required for RAGAS evaluation when OFFLINE_MODE=false. "
                "Add GROQ_API_KEY in .env or save your key in Settings.",
                code="missing_api_key",
            )

        out: dict[str, float | None] = {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }
        errors: list[str] = []
        metric_errors: dict[str, str] = {}
        call_logs: list[dict[str, Any]] = []
        call_breakdown: dict[str, int] = {}
        llm_calls = 0
        is_refusal: bool | None = None

        for metric_name in llm_metrics:
            if not self.settings.offline_mode:
                cache_key = _hash_metric_key(
                    metric_name, question, answer, contexts, reference, judge_model
                )
                cached = await self.cache.find_one({"cache_key": cache_key})
                if cached is not None and cached.get("score") is not None:
                    out[metric_name] = float(cached["score"])
                    if metric_name == "answer_relevancy" and cached.get("is_refusal") is not None:
                        is_refusal = bool(cached["is_refusal"])
                    continue

            if self.settings.offline_mode:
                score_val = _offline_heuristic_metric(
                    metric_name, question, answer, contexts, reference
                )
                est_calls = estimate_calls_per_question([metric_name], top_k=max(1, len(contexts))).get(
                    metric_name, 1
                )
                llm_calls += est_calls
                call_breakdown[metric_name] = call_breakdown.get(metric_name, 0) + est_calls
                for _ in range(est_calls):
                    call_logs.append(
                        {
                            "metric": metric_name,
                            "model": judge_model,
                            "prompt_tokens": 40,
                            "completion_tokens": 20,
                            "latency_ms": 5,
                            "raw_output": f"{{\"score\": {score_val}}}",
                            "error": None,
                        }
                    )
            else:
                try:
                    res = await self._score_single_metric_groq(
                        metric_name=metric_name,
                        provider=judge_provider,
                        model=judge_model,
                        question=question,
                        answer=answer,
                        contexts=contexts,
                        reference=reference,
                    )
                    if len(res) == 2:
                        score_val, calls_made = res  # type: ignore[misc]
                        metric_logs: list[dict[str, Any]] = []
                    else:
                        score_val, calls_made, metric_logs, m_refusal = res  # type: ignore[misc]
                        if metric_name == "answer_relevancy":
                            is_refusal = m_refusal
                    llm_calls += calls_made
                    call_breakdown[metric_name] = call_breakdown.get(metric_name, 0) + calls_made
                    call_logs.extend(metric_logs)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "RAGAS judge failed for metric",
                        extra={"metric": metric_name, "error": err_msg},
                    )
                    errors.append(f"{metric_name}: {type(exc).__name__}")
                    metric_errors[metric_name] = err_msg
                    out[metric_name] = None
                    continue

            out[metric_name] = score_val
            if not self.settings.offline_mode:
                await self.cache.update_one(
                    {"cache_key": cache_key},
                    {
                        "$set": {
                            "cache_key": cache_key,
                            "metric": metric_name,
                            "judge_model": judge_model,
                            "score": score_val,
                            "is_refusal": is_refusal if metric_name == "answer_relevancy" else None,
                            "updated_at": datetime.now(UTC),
                        }
                    },
                    upsert=True,
                )

        return RagasScores(
            faithfulness=out["faithfulness"],
            answer_relevancy=out["answer_relevancy"],
            context_precision=out["context_precision"],
            context_recall=out["context_recall"],
            is_refusal=is_refusal,
            error="; ".join(errors) if errors else None,
            metric_errors=metric_errors,
            llm_calls=llm_calls,
            call_logs=call_logs,
            call_breakdown=call_breakdown,
        )

    async def _score_single_metric_groq(
        self,
        *,
        metric_name: str,
        question: str,
        answer: str,
        contexts: list[str],
        reference: str | None,
        provider: str = "groq",
        model: str = "llama-3.1-8b-instant",
    ) -> tuple[float, int, list[dict[str, Any]], bool]:
        async with self.semaphore:
            router = build_llm_router(
                self.settings,
                preferred_provider=provider,
                user_groq_key=self.groq_key,
                user_gemini_key=self.gemini_key,
                interactive=False,
                on_retry=self.on_retry,
            )
            embedder = build_embedding_provider(
                self.settings, user_gemini_key=self.gemini_key
            )

            if metric_name == "answer_relevancy":
                return await self._score_answer_relevancy_json(
                    router=router,
                    model=model,
                    embedder=embedder,
                    question=question,
                    answer=answer,
                )

            from ragas import EvaluationDataset, RunConfig, SingleTurnSample, aevaluate
            from ragas.metrics import (
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )

            ragas_llm, ragas_emb, call_counter, call_logs = _build_ragas_adapters(
                router, model, embedder, metric_name
            )
            metric_map = {
                "faithfulness": Faithfulness(llm=ragas_llm),
                "context_precision": ContextPrecision(llm=ragas_llm),
                "context_recall": ContextRecall(llm=ragas_llm),
            }
            metric_obj = metric_map[metric_name]
            sample = SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=reference or answer,
            )
            dataset = EvaluationDataset(samples=[sample])
            run_cfg = RunConfig(
                timeout=max(60, int(self.settings.eval_question_timeout_seconds)),
                max_retries=1,
                max_workers=1,
            )
            result = await aevaluate(
                dataset=dataset,
                metrics=[metric_obj],
                llm=ragas_llm,
                embeddings=ragas_emb,
                run_config=run_cfg,
                show_progress=False,
            )
            df = result.to_pandas()  # type: ignore[union-attr]
            if df.empty:
                raise ValueError(f"RAGAS returned empty dataframe for {metric_name}")
            val = df.iloc[0].get(metric_name)
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"RAGAS returned non-numeric score for {metric_name}: {val!r}") from exc
            if math.isnan(fval):
                raise ValueError(f"RAGAS returned NaN for {metric_name}")
            return (round(fval, 4), call_counter[0], call_logs, False)
