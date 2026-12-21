import re
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class CachedBM25:
    version: int
    bm25: BM25Okapi
    chunks: list[dict[str, Any]]


class BM25IndexManager:
    """In-memory per-project BM25 index with explicit version-counter invalidation."""

    def __init__(self) -> None:
        self._versions: dict[str, int] = {}
        self._cache: dict[str, CachedBM25] = {}

    def get_version(self, project_id: str) -> int:
        return self._versions.get(project_id, 0)

    def invalidate(self, project_id: str) -> int:
        new_ver = self._versions.get(project_id, 0) + 1
        self._versions[project_id] = new_ver
        self._cache.pop(project_id, None)
        return new_ver

    def search(
        self,
        project_id: str,
        chunks: list[dict[str, Any]],
        query: str,
        top_k: int,
    ) -> list[tuple[dict[str, Any], float, int]]:
        """Return list of (chunk_doc, bm25_score, 1-based rank)."""
        if not chunks:
            return []

        version = self.get_version(project_id)
        cached = self._cache.get(project_id)
        if cached is None or cached.version != version or len(cached.chunks) != len(chunks):
            corpus = [tokenize(c["content"]) or ["empty"] for c in chunks]
            bm25 = BM25Okapi(corpus)
            cached = CachedBM25(version=version, bm25=bm25, chunks=chunks)
            self._cache[project_id] = cached

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = cached.bm25.get_scores(q_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]

        results: list[tuple[dict[str, Any], float, int]] = []
        for rank_idx, (chunk_idx, score_val) in enumerate(ranked, start=1):
            if float(score_val) <= 0.0 and rank_idx > 1:
                continue
            results.append((cached.chunks[chunk_idx], float(score_val), rank_idx))
        return results


bm25_manager = BM25IndexManager()
