import asyncio
import hashlib
import math
import re
from abc import ABC, abstractmethod

from google import genai
from google.genai import types
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.config import Settings
from app.core.exceptions import BadRequestError

_WORD_RE = re.compile(r"[a-z0-9]+")


def _is_transient_genai_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    return any(tok in msg for tok in ("429", "500", "502", "503", "504", "timeout", "rate"))


class EmbeddingProvider(ABC):
    model_name: str
    dimension: int

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-embedding-2",
        dimension: int = 768,
        batch_size: int = 32,
        max_concurrency: int = 4,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.semaphore = asyncio.Semaphore(max_concurrency)

    @retry(
        retry=retry_if_exception(_is_transient_genai_error),
        wait=wait_exponential_jitter(initial=1.0, max=16.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        content_items = [
            types.Content(parts=[types.Part.from_text(text=t)]) for t in texts
        ]
        async with self.semaphore:
            response = await self.client.aio.models.embed_content(
                model=self.model_name,
                contents=content_items,  # type: ignore[arg-type]
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension,
                ),
            )
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}"
            )
        return [list(e.values or []) for e in embeddings]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batches = [
            texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)
        ]
        results = await asyncio.gather(
            *(self._embed_batch(b, "RETRIEVAL_DOCUMENT") for b in batches)
        )
        return [vec for batch_vecs in results for vec in batch_vecs]

    async def embed_query(self, text: str) -> list[float]:
        vecs = await self._embed_batch([text], "RETRIEVAL_QUERY")
        return vecs[0] if vecs else [0.0] * self.dimension


class DeterministicFakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic local embedder for offline seeding and tests."""

    def __init__(self, model_name: str = "gemini-embedding-2", dimension: int = 768) -> None:
        self.model_name = model_name
        self.dimension = dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            tokens = [text.lower() or "empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def build_embedding_provider(
    settings: Settings, user_gemini_key: str | None = None
) -> EmbeddingProvider:
    if settings.offline_mode:
        return DeterministicFakeEmbeddingProvider(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
        )
    api_key = user_gemini_key or settings.gemini_api_key
    if not api_key:
        raise BadRequestError(
            "Gemini API key is required for embeddings when OFFLINE_MODE=false. "
            "Add GEMINI_API_KEY in .env or save your Gemini key in Settings.",
            code="missing_api_key",
        )
    return GeminiEmbeddingProvider(
        api_key=api_key,
        model_name=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )
