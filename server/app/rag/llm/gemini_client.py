import time
from collections.abc import AsyncIterator

from google import genai
from google.genai import types

from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMProviderError, LLMResult


class GeminiLLMClient(BaseLLMClient):
    provider_name = "gemini"

    def __init__(self, api_key: str, default_model: str = "gemini-2.5-flash") -> None:
        self.client = genai.Client(api_key=api_key)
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
        chosen_model = model if model.startswith("gemini") else self.default_model
        system_parts = [m.content for m in messages if m.role == "system"]
        user_parts = [m.content for m in messages if m.role != "system"]
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        prompt_text = "\n\n".join(user_parts)

        start = time.perf_counter()
        try:
            cfg_kwargs: dict[str, object] = {
                "system_instruction": system_instruction,
                "temperature": temperature,
                "top_p": top_p,
                "max_output_tokens": max_tokens,
            }
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"
            resp = await self.client.aio.models.generate_content(
                model=chosen_model,
                contents=prompt_text,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        except Exception as exc:
            msg = str(exc).lower()
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            status_code = int(code) if isinstance(code, int) else None
            transient = (
                status_code in {429, 500, 502, 503, 504}
                or any(tok in msg for tok in ("429", "503", "timeout", "unavailable", "rate"))
            )
            retry_after: float | None = None
            if status_code == 429:
                import re
                m = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", msg)
                if m:
                    retry_after = float(m.group(1))
            raw_msg = str(exc)
            raise LLMProviderError(
                f"Gemini error: {type(exc).__name__}: {raw_msg[:300]}",
                provider="gemini",
                status_code=status_code,
                is_transient=transient,
                retry_after=retry_after,
                raw_message=raw_msg,
            ) from exc

        elapsed_ms = max(1, int((time.perf_counter() - start) * 1000))
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        t_tok = int(getattr(usage, "total_token_count", p_tok + c_tok) or (p_tok + c_tok))
        return LLMResult(
            content=text,
            provider="gemini",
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
        chosen_model = model if model.startswith("gemini") else self.default_model
        system_parts = [m.content for m in messages if m.role == "system"]
        user_parts = [m.content for m in messages if m.role != "system"]
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        prompt_text = "\n\n".join(user_parts)
        try:
            stream = await self.client.aio.models.generate_content_stream(
                model=chosen_model,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    top_p=top_p,
                    max_output_tokens=max_tokens,
                ),
            )
            async for chunk in stream:
                txt = getattr(chunk, "text", None)
                if txt:
                    yield txt
        except Exception as exc:
            msg = str(exc).lower()
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            status_code = int(code) if isinstance(code, int) else None
            transient = (
                status_code in {429, 500, 502, 503, 504}
                or any(tok in msg for tok in ("429", "503", "timeout", "unavailable", "rate"))
            )
            raise LLMProviderError(
                f"Gemini error: {type(exc).__name__}",
                provider="gemini",
                status_code=status_code,
                is_transient=transient,
            ) from exc
