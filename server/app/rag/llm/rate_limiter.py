import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from app.core.config import Settings


@dataclass
class _BucketState:
    rpm: int
    tpm: int
    max_concurrency: int
    req_tokens: float = 0.0
    tok_tokens: float = 0.0
    last_refill: float = field(default_factory=time.monotonic)
    blocked_until: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    semaphore: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.req_tokens = float(self.rpm)
        self.tok_tokens = float(self.tpm)
        self.semaphore = asyncio.Semaphore(self.max_concurrency)

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        if elapsed > 0.0:
            self.req_tokens = min(float(self.rpm), self.req_tokens + elapsed * (self.rpm / 60.0))
            self.tok_tokens = min(float(self.tpm), self.tok_tokens + elapsed * (self.tpm / 60.0))
            self.last_refill = now


class ProviderTokenBucketLimiter:
    """Shared async token-bucket rate limiter and concurrency cap per (provider, model)."""

    def __init__(self, default_max_concurrency: int = 2) -> None:
        self._default_max_concurrency = default_max_concurrency
        self._buckets: dict[tuple[str, str], _BucketState] = {}

    def configure(
        self,
        provider: str,
        model: str,
        *,
        rpm: int,
        tpm: int,
        max_concurrency: int | None = None,
    ) -> None:
        key = (provider.lower(), model)
        conc = max_concurrency if max_concurrency is not None else self._default_max_concurrency
        self._buckets[key] = _BucketState(rpm=max(1, rpm), tpm=max(100, tpm), max_concurrency=max(1, conc))

    def _get_bucket(self, provider: str, model: str) -> _BucketState:
        p = provider.lower()
        key = (p, model)
        if key in self._buckets:
            return self._buckets[key]
        wildcard = (p, "*")
        if wildcard in self._buckets:
            base = self._buckets[wildcard]
            self.configure(p, model, rpm=base.rpm, tpm=base.tpm, max_concurrency=base.max_concurrency)
            return self._buckets[key]
        # Safe free-tier defaults
        rpm = 30 if p == "groq" else 15
        tpm = 6000 if p == "groq" else 32000
        self.configure(p, model, rpm=rpm, tpm=tpm, max_concurrency=self._default_max_concurrency)
        return self._buckets[key]

    @asynccontextmanager
    async def acquire(
        self, provider: str, model: str, *, estimated_tokens: int = 500
    ) -> AsyncIterator[None]:
        bucket = self._get_bucket(provider, model)
        async with bucket.semaphore:
            needed_tokens = float(min(max(1, estimated_tokens), bucket.tpm))
            while True:
                wait_for = 0.0
                async with bucket.lock:
                    now = time.monotonic()
                    bucket._refill(now)
                    if now < bucket.blocked_until:
                        wait_for = bucket.blocked_until - now
                    elif bucket.req_tokens >= 1.0 and bucket.tok_tokens >= needed_tokens:
                        bucket.req_tokens -= 1.0
                        bucket.tok_tokens -= needed_tokens
                        break
                    else:
                        req_deficit = max(0.0, 1.0 - bucket.req_tokens)
                        tok_deficit = max(0.0, needed_tokens - bucket.tok_tokens)
                        req_wait = req_deficit / (bucket.rpm / 60.0) if req_deficit > 0 else 0.0
                        tok_wait = tok_deficit / (bucket.tpm / 60.0) if tok_deficit > 0 else 0.0
                        wait_for = max(req_wait, tok_wait, 0.01)
                await asyncio.sleep(wait_for)
            yield

    async def penalize(self, provider: str, model: str, retry_after_seconds: float) -> None:
        bucket = self._get_bucket(provider, model)
        async with bucket.lock:
            now = time.monotonic()
            bucket.blocked_until = max(bucket.blocked_until, now + max(0.0, retry_after_seconds))

    async def record_usage(
        self, provider: str, model: str, *, actual_tokens: int, estimated_tokens: int = 500
    ) -> None:
        delta = actual_tokens - estimated_tokens
        if delta <= 0:
            return
        bucket = self._get_bucket(provider, model)
        async with bucket.lock:
            bucket.tok_tokens = max(0.0, bucket.tok_tokens - float(delta))


_SHARED_LIMITER: ProviderTokenBucketLimiter | None = None


def get_shared_rate_limiter(settings: Settings) -> ProviderTokenBucketLimiter:
    global _SHARED_LIMITER
    if _SHARED_LIMITER is None:
        _SHARED_LIMITER = ProviderTokenBucketLimiter(
            default_max_concurrency=settings.eval_max_concurrency
        )
        _SHARED_LIMITER.configure(
            "groq",
            "*",
            rpm=settings.groq_rpm,
            tpm=settings.groq_tpm,
            max_concurrency=settings.eval_max_concurrency,
        )
        _SHARED_LIMITER.configure(
            "gemini",
            "*",
            rpm=settings.gemini_rpm,
            tpm=settings.gemini_tpm,
            max_concurrency=settings.eval_max_concurrency,
        )
        _SHARED_LIMITER.configure(
            "groq",
            settings.eval_judge_model,
            rpm=max(settings.groq_rpm, 30),
            tpm=max(settings.groq_tpm, 6000),
            max_concurrency=settings.eval_max_concurrency,
        )
    return _SHARED_LIMITER
