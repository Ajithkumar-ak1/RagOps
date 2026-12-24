from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResult:
    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int


class LLMProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        is_transient: bool = False,
        retry_after: float | None = None,
        raw_message: str | None = None,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.is_transient = is_transient
        self.retry_after = retry_after
        self.raw_message = raw_message or message
        self.attempt_timings: list[dict[str, Any]] = []
        super().__init__(message)


class BaseLLMClient(ABC):
    provider_name: str

    @abstractmethod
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
        raise NotImplementedError

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        res = await self.generate(
            messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        if res.content:
            yield res.content
