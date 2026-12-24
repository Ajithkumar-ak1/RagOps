import asyncio
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.core.logging import get_logger
from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMProviderError, LLMResult
from app.rag.llm.gemini_client import GeminiLLMClient
from app.rag.llm.groq_client import GroqLLMClient
from app.rag.llm.rate_limiter import ProviderTokenBucketLimiter, get_shared_rate_limiter

logger = get_logger(__name__)

_CHUNK_BLOCK_RE = re.compile(r"\[([a-f0-9]{24}|[a-zA-Z0-9_-]+)\]\s*\(source:\s*([^)]+)\)\s*\n(.+?)(?=\n\[|\n</retrieved_context>)", re.DOTALL)


class OfflineFakeLLMClient(BaseLLMClient):
    """Deterministic grounded LLM for offline mode and integration tests."""

    def __init__(self, provider_name: str = "groq") -> None:
        self.provider_name = provider_name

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
        user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
        blocks = _CHUNK_BLOCK_RE.findall(user_msg)
        if not blocks:
            answer = "I could not find relevant information in the uploaded project documents."
        else:
            snippets = []
            for cid, src, body in blocks[:2]:
                first_line = body.strip().splitlines()[0][:180]
                snippets.append(f"{first_line} [{cid}] ({src})")
            answer = " ".join(snippets)

        prompt_tokens = max(20, sum(len(m.content) // 4 for m in messages))
        completion_tokens = max(10, len(answer) // 4)
        return LLMResult(
            content=answer,
            provider=self.provider_name,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=12,
        )


@dataclass
class RoutedLLMResult:
    result: LLMResult
    attempts: int
    fallback_used: bool
    fallback_reason: str | None
    attempt_timings: list[dict[str, Any]] = field(default_factory=list)


class LLMRouter:
    """Routes LLM calls to primary (Groq) with retry on transient errors and fallback to Gemini."""

    def __init__(
        self,
        *,
        primary: BaseLLMClient,
        fallback: BaseLLMClient | None = None,
        max_retries: int = 2,
        base_delay_seconds: float = 0.25,
        request_timeout_seconds: float | None = None,
        rate_limiter: ProviderTokenBucketLimiter | None = None,
        on_retry: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.rate_limiter = rate_limiter
        self.on_retry = on_retry

    @staticmethod
    def _resolve_client_model(client: BaseLLMClient, requested_model: str) -> str:
        default_model = getattr(client, "default_model", "") or requested_model
        if client.provider_name == "groq":
            return default_model if (not requested_model or requested_model.startswith("gemini")) else requested_model
        if client.provider_name == "gemini":
            return requested_model if requested_model.startswith("gemini") else default_model
        return requested_model

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        simulate_primary_failure: bool = False,
        json_mode: bool = False,
    ) -> RoutedLLMResult:
        attempts = 0
        last_error: LLMProviderError | None = None
        attempt_timings: list[dict[str, Any]] = []
        primary_model = self._resolve_client_model(self.primary, model)

        if simulate_primary_failure:
            attempts = 1
            last_error = LLMProviderError(
                "Simulated Groq 429 rate limit",
                provider=self.primary.provider_name,
                status_code=429,
                is_transient=True,
            )
            attempt_timings.append(
                {
                    "attempt": 1,
                    "provider": self.primary.provider_name,
                    "model": primary_model,
                    "duration_ms": 1,
                    "latency_ms": 1,
                    "status": "error",
                    "status_code": 429,
                    "retry_after": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "raw_output": "",
                    "error": str(last_error),
                }
            )
        else:
            est_tokens = max(100, sum(len(m.content) // 4 for m in messages) + max_tokens // 2)
            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                t_start = time.perf_counter()
                try:
                    if self.rate_limiter is not None:
                        async with self.rate_limiter.acquire(
                            self.primary.provider_name, model, estimated_tokens=est_tokens
                        ):
                            kwargs: dict[str, Any] = {
                                "model": model,
                                "temperature": temperature,
                                "top_p": top_p,
                                "max_tokens": max_tokens,
                            }
                            if json_mode and "json_mode" in getattr(self.primary.generate, "__code__", type("", (), {"co_varnames": ()})()).co_varnames:
                                kwargs["json_mode"] = True
                            coro = self.primary.generate(messages, **kwargs)
                            if self.request_timeout_seconds is not None:
                                res = await asyncio.wait_for(
                                    coro, timeout=self.request_timeout_seconds
                                )
                            else:
                                res = await coro
                        await self.rate_limiter.record_usage(
                            self.primary.provider_name,
                            model,
                            actual_tokens=res.total_tokens,
                            estimated_tokens=est_tokens,
                        )
                    else:
                        kwargs_no_rl: dict[str, Any] = {
                            "model": model,
                            "temperature": temperature,
                            "top_p": top_p,
                            "max_tokens": max_tokens,
                        }
                        if json_mode and "json_mode" in getattr(self.primary.generate, "__code__", type("", (), {"co_varnames": ()})()).co_varnames:
                            kwargs_no_rl["json_mode"] = True
                        coro = self.primary.generate(messages, **kwargs_no_rl)
                        if self.request_timeout_seconds is not None:
                            res = await asyncio.wait_for(coro, timeout=self.request_timeout_seconds)
                        else:
                            res = await coro
                    dur_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                    attempt_timings.append(
                        {
                            "attempt": attempts,
                            "provider": res.provider or self.primary.provider_name,
                            "model": res.model or primary_model,
                            "duration_ms": dur_ms,
                            "latency_ms": res.latency_ms or dur_ms,
                            "status": "ok",
                            "status_code": 200,
                            "retry_after": None,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.total_tokens,
                            "raw_output": res.content[:2000],
                            "error": None,
                        }
                    )
                    return RoutedLLMResult(
                        result=res,
                        attempts=attempts,
                        fallback_used=False,
                        fallback_reason=None,
                        attempt_timings=attempt_timings,
                    )
                except TimeoutError:
                    dur_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                    last_error = LLMProviderError(
                        f"{self.primary.provider_name} timed out after {self.request_timeout_seconds}s",
                        provider=self.primary.provider_name,
                        status_code=504,
                        is_transient=True,
                    )
                    attempt_timings.append(
                        {
                            "attempt": attempts,
                            "provider": self.primary.provider_name,
                            "model": primary_model,
                            "duration_ms": dur_ms,
                            "latency_ms": dur_ms,
                            "status": "error",
                            "status_code": 504,
                            "retry_after": None,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "raw_output": "",
                            "error": str(last_error),
                        }
                    )
                except LLMProviderError as exc:
                    dur_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                    last_error = exc
                    attempt_timings.append(
                        {
                            "attempt": attempts,
                            "provider": exc.provider or self.primary.provider_name,
                            "model": primary_model,
                            "duration_ms": dur_ms,
                            "latency_ms": dur_ms,
                            "status": "error",
                            "status_code": exc.status_code,
                            "retry_after": exc.retry_after,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "raw_output": "",
                            "error": str(exc),
                        }
                    )
                    if not exc.is_transient:
                        # Never retry 4xx (except 429 which has is_transient=True)
                        break

                if attempt < self.max_retries:
                    jitter = random.uniform(0, 0.05 if self.base_delay_seconds <= 0.1 else 0.1)
                    if (
                        last_error is not None
                        and last_error.retry_after is not None
                        and last_error.retry_after > 0
                    ):
                        delay = last_error.retry_after + jitter
                    else:
                        delay = self.base_delay_seconds * (2**attempt) + jitter
                    if (
                        self.rate_limiter is not None
                        and last_error is not None
                        and last_error.status_code == 429
                    ):
                        await self.rate_limiter.penalize(
                            self.primary.provider_name, model, delay
                        )
                    if self.on_retry is not None and last_error is not None:
                        msg = (
                            f"{self.primary.provider_name.title()} rate limit, retrying in {delay:.1f}s"
                            if last_error.status_code == 429
                            else f"{self.primary.provider_name.title()} transient error, retrying in {delay:.1f}s"
                        )
                        maybe_coro = self.on_retry(msg)
                        if asyncio.iscoroutine(maybe_coro):
                            await maybe_coro
                    await asyncio.sleep(delay)

        if last_error is not None and not last_error.is_transient and last_error.status_code != 404:
            last_error.attempt_timings = list(attempt_timings)
            raise last_error

        if self.fallback is not None:
            reason = str(last_error) if last_error else "Primary provider failed"
            fallback_model = self._resolve_client_model(self.fallback, model)
            logger.warning(
                "LLM primary failed; falling back",
                extra={
                    "primary": self.primary.provider_name,
                    "fallback": self.fallback.provider_name,
                    "model": model,
                    "reason": reason,
                },
            )
            t_fb = time.perf_counter()
            fb_kwargs: dict[str, Any] = {
                "model": model,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
            if json_mode and "json_mode" in getattr(self.fallback.generate, "__code__", type("", (), {"co_varnames": ()})()).co_varnames:
                fb_kwargs["json_mode"] = True
            try:
                fb_coro = self.fallback.generate(messages, **fb_kwargs)
                if self.request_timeout_seconds is not None:
                    fb_res = await asyncio.wait_for(fb_coro, timeout=self.request_timeout_seconds)
                else:
                    fb_res = await fb_coro
            except TimeoutError:
                fb_dur_ms = max(1, int((time.perf_counter() - t_fb) * 1000))
                fb_err = LLMProviderError(
                    f"{self.fallback.provider_name} timed out after {self.request_timeout_seconds}s",
                    provider=self.fallback.provider_name,
                    status_code=504,
                    is_transient=True,
                )
                attempt_timings.append(
                    {
                        "attempt": attempts + 1,
                        "provider": self.fallback.provider_name,
                        "model": fallback_model,
                        "duration_ms": fb_dur_ms,
                        "latency_ms": fb_dur_ms,
                        "status": "error",
                        "status_code": 504,
                        "retry_after": None,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "raw_output": "",
                        "error": str(fb_err),
                    }
                )
                fb_err.attempt_timings = list(attempt_timings)
                raise fb_err from None
            except LLMProviderError as exc:
                fb_dur_ms = max(1, int((time.perf_counter() - t_fb) * 1000))
                attempt_timings.append(
                    {
                        "attempt": attempts + 1,
                        "provider": exc.provider or self.fallback.provider_name,
                        "model": fallback_model,
                        "duration_ms": fb_dur_ms,
                        "latency_ms": fb_dur_ms,
                        "status": "error",
                        "status_code": exc.status_code,
                        "retry_after": exc.retry_after,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "raw_output": "",
                        "error": str(exc),
                    }
                )
                exc.attempt_timings = list(attempt_timings)
                raise
            fb_dur_ms = max(1, int((time.perf_counter() - t_fb) * 1000))
            attempt_timings.append(
                {
                    "attempt": attempts + 1,
                    "provider": fb_res.provider or self.fallback.provider_name,
                    "model": fb_res.model or fallback_model,
                    "duration_ms": fb_dur_ms,
                    "latency_ms": fb_res.latency_ms or fb_dur_ms,
                    "status": "ok",
                    "status_code": 200,
                    "retry_after": None,
                    "prompt_tokens": fb_res.prompt_tokens,
                    "completion_tokens": fb_res.completion_tokens,
                    "total_tokens": fb_res.total_tokens,
                    "raw_output": fb_res.content[:2000],
                    "error": None,
                }
            )
            return RoutedLLMResult(
                result=fb_res,
                attempts=attempts + 1,
                fallback_used=True,
                fallback_reason=reason,
                attempt_timings=attempt_timings,
            )

        if last_error is not None:
            last_error.attempt_timings = list(attempt_timings)
            raise last_error
        raise LLMProviderError("No LLM provider available", provider="none", is_transient=False)

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        simulate_primary_failure: bool = False,
    ) -> AsyncIterator[tuple[str, dict[str, Any] | None]]:
        """Yields (token_delta, None) during streaming and ("", metadata) at completion."""
        t0 = time.perf_counter()
        if not simulate_primary_failure:
            try:
                emitted = False
                async for delta in self.primary.generate_stream(
                    messages,
                    model=model,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                ):
                    emitted = True
                    yield (delta, None)
                dur_ms = max(1, int((time.perf_counter() - t0) * 1000))
                yield (
                    "",
                    {
                        "provider": self.primary.provider_name,
                        "model": model,
                        "fallback_used": False,
                        "fallback_reason": None,
                        "latency_ms": dur_ms,
                    },
                )
                return
            except LLMProviderError as exc:
                if emitted or self.fallback is None or (not exc.is_transient and exc.status_code != 404):
                    raise
                reason = str(exc)
        else:
            reason = "Simulated primary failure"

        if self.fallback is None:
            raise LLMProviderError("No LLM provider available", provider="none", is_transient=False)

        async for delta in self.fallback.generate_stream(
            messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        ):
            yield (delta, None)
        dur_ms = max(1, int((time.perf_counter() - t0) * 1000))
        yield (
            "",
            {
                "provider": f"{self.fallback.provider_name} (fallback)",
                "model": model,
                "fallback_used": True,
                "fallback_reason": reason,
                "latency_ms": dur_ms,
            },
        )


def build_llm_router(
    settings: Settings,
    *,
    preferred_provider: str = "groq",
    user_groq_key: str | None = None,
    user_gemini_key: str | None = None,
    interactive: bool = False,
    on_retry: Callable[[str], Awaitable[None] | None] | None = None,
) -> LLMRouter:
    max_retries = 1 if interactive else 3
    base_delay = 0.1 if interactive else 0.5
    timeout_sec: float | None = 4.0 if interactive else settings.eval_llm_timeout_seconds
    limiter = None if settings.offline_mode else get_shared_rate_limiter(settings)

    if settings.offline_mode:
        groq_fake = OfflineFakeLLMClient("groq")
        gemini_fake = OfflineFakeLLMClient("gemini")
        if preferred_provider == "gemini":
            return LLMRouter(
                primary=gemini_fake,
                fallback=groq_fake,
                max_retries=max_retries,
                base_delay_seconds=0.01,
                request_timeout_seconds=timeout_sec,
            )
        return LLMRouter(
            primary=groq_fake,
            fallback=gemini_fake,
            max_retries=max_retries,
            base_delay_seconds=0.01,
            request_timeout_seconds=timeout_sec,
        )

    groq_key = user_groq_key or settings.groq_api_key
    gemini_key = user_gemini_key or settings.gemini_api_key

    groq_client: BaseLLMClient | None = (
        GroqLLMClient(groq_key, settings.groq_model, timeout_seconds=timeout_sec)
        if groq_key
        else None
    )
    gemini_client: BaseLLMClient | None = (
        GeminiLLMClient(gemini_key, settings.gemini_model) if gemini_key else None
    )

    if groq_client is None and gemini_client is None:
        raise BadRequestError(
            "No LLM API key configured when OFFLINE_MODE=false. "
            "Add GROQ_API_KEY or GEMINI_API_KEY in .env, or save your keys in Settings.",
            code="missing_api_key",
        )

    if preferred_provider == "gemini" and gemini_client is not None:
        return LLMRouter(
            primary=gemini_client,
            fallback=groq_client,
            max_retries=max_retries,
            base_delay_seconds=base_delay,
            request_timeout_seconds=timeout_sec,
            rate_limiter=limiter,
            on_retry=on_retry,
        )
    if groq_client is not None:
        return LLMRouter(
            primary=groq_client,
            fallback=gemini_client,
            max_retries=max_retries,
            base_delay_seconds=base_delay,
            request_timeout_seconds=timeout_sec,
            rate_limiter=limiter,
            on_retry=on_retry,
        )
    assert gemini_client is not None
    return LLMRouter(
        primary=gemini_client,
        fallback=None,
        max_retries=max_retries,
        base_delay_seconds=base_delay,
        request_timeout_seconds=timeout_sec,
        rate_limiter=limiter,
        on_retry=on_retry,
    )
