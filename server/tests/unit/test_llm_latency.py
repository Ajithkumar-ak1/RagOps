import time

from app.core.config import Settings
from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMProviderError, LLMResult
from app.rag.llm.router import LLMRouter, build_llm_router
from cryptography.fernet import Fernet


class _Mock429Client(BaseLLMClient):
    def __init__(self, provider_name: str, *, fail_429: bool = True) -> None:
        self.provider_name = provider_name
        self.fail_429 = fail_429
        self.calls = 0

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> LLMResult:
        self.calls += 1
        if self.fail_429:
            raise LLMProviderError(
                "Groq HTTP 429",
                provider=self.provider_name,
                status_code=429,
                is_transient=True,
            )
        return LLMResult(
            content="fallback answer",
            provider=self.provider_name,
            model=model,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            latency_ms=5,
        )


async def test_interactive_router_429_falls_back_within_budget() -> None:
    primary = _Mock429Client("groq", fail_429=True)
    fallback = _Mock429Client("gemini", fail_429=False)
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        max_retries=1,
        base_delay_seconds=0.1,
        request_timeout_seconds=4.0,
    )
    t0 = time.perf_counter()
    routed = await router.generate(
        [LLMMessage(role="user", content="who is ajith?")],
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        top_p=1.0,
        max_tokens=256,
    )
    elapsed = time.perf_counter() - t0

    assert primary.calls == 2  # 1 initial + 1 retry
    assert fallback.calls == 1
    assert routed.fallback_used is True
    assert routed.fallback_reason is not None
    assert "429" in routed.fallback_reason
    assert elapsed < 1.0
    assert len(routed.attempt_timings) == 3
    assert routed.attempt_timings[0]["provider"] == "groq"
    assert routed.attempt_timings[0]["status"] == "error"
    assert routed.attempt_timings[2]["provider"] == "gemini"
    assert routed.attempt_timings[2]["status"] == "ok"


def test_build_llm_router_interactive_vs_background() -> None:
    cfg = Settings(
        env="test",
        jwt_secret="a" * 32,
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=False,
        groq_api_key="gsk_test",
        gemini_api_key="AIza_test",
    )
    interactive_router = build_llm_router(cfg, interactive=True)
    bg_router = build_llm_router(cfg, interactive=False)

    assert interactive_router.max_retries == 1
    assert interactive_router.request_timeout_seconds == 4.0
    assert bg_router.max_retries >= 2
    assert bg_router.request_timeout_seconds == cfg.eval_llm_timeout_seconds
