import time
from collections.abc import AsyncIterator

from groq import APIConnectionError, APIStatusError, APITimeoutError, AsyncGroq

from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMProviderError, LLMResult


class GroqLLMClient(BaseLLMClient):
    provider_name = "groq"

    def __init__(
        self,
        api_key: str,
        default_model: str = "llama-3.3-70b-versatile",
        timeout_seconds: float | None = None,
    ) -> None:
        self.client = AsyncGroq(
            api_key=api_key,
            timeout=timeout_seconds if timeout_seconds is not None else 60.0,
            max_retries=0,
        )
        self.default_model = default_model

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
        chosen_model = (
            self.default_model if (not model or model.startswith("gemini")) else model
        )
        start = time.perf_counter()
        try:
            kwargs: dict[str, object] = {
                "model": chosen_model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = await self.client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
        except (APITimeoutError, APIConnectionError) as exc:
            raise LLMProviderError(
                f"Groq transient error: {type(exc).__name__}",
                provider="groq",
                status_code=504,
                is_transient=True,
                raw_message=str(exc),
            ) from exc
        except APIStatusError as exc:
            code = getattr(exc, "status_code", 500)
            transient = code == 429 or (500 <= code < 600)
            retry_after: float | None = None
            resp = getattr(exc, "response", None)
            if resp is not None:
                ra_raw = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                if ra_raw:
                    try:
                        retry_after = max(0.0, float(ra_raw))
                    except ValueError:
                        retry_after = None
            raw_msg = str(exc)
            raise LLMProviderError(
                f"Groq HTTP {code}: {raw_msg[:300]}",
                provider="groq",
                status_code=code,
                is_transient=transient,
                retry_after=retry_after,
                raw_message=raw_msg,
            ) from exc

        elapsed_ms = max(1, int((time.perf_counter() - start) * 1000))
        choice = resp.choices[0].message.content or ""
        usage = resp.usage
        p_tok = int(usage.prompt_tokens) if usage else 0
        c_tok = int(usage.completion_tokens) if usage else 0
        t_tok = int(usage.total_tokens) if usage else (p_tok + c_tok)
        return LLMResult(
            content=choice,
            provider="groq",
            model=chosen_model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            latency_ms=elapsed_ms,
        )

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        chosen_model = (
            self.default_model if (not model or model.startswith("gemini")) else model
        )
        try:
            stream = await self.client.chat.completions.create(
                model=chosen_model,
                messages=[{"role": m.role, "content": m.content} for m in messages],  # type: ignore[misc]
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:  # type: ignore[union-attr]
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except (APITimeoutError, APIConnectionError) as exc:
            raise LLMProviderError(
                f"Groq transient error: {type(exc).__name__}",
                provider="groq",
                status_code=504,
                is_transient=True,
            ) from exc
        except APIStatusError as exc:
            code = getattr(exc, "status_code", 500)
            transient = code == 429 or (500 <= code < 600)
            raise LLMProviderError(
                f"Groq HTTP {code}",
                provider="groq",
                status_code=code,
                is_transient=transient,
            ) from exc
