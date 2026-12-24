from dataclasses import dataclass
from typing import Any

import numpy as np
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import OperationFailure

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.db.indexes import VECTOR_INDEX_NAME
from app.rag.bm25_index import bm25_manager
from app.rag.embeddings import EmbeddingProvider
from app.rag.fusion import reciprocal_rank_fusion
from app.repositories.document_repo import DocumentRepository
from app.schemas.pipeline import RetrievalMode


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    content: str
    dense_rank: int | None
    bm25_rank: int | None
    fused_score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    chunk_index: int = 0

    @property
    def source_label(self) -> str:
        if self.page is not None:
            return f"{self.filename} p.{self.page}"
        return self.filename


class Retriever:
    def __init__(self, db: AsyncDatabase[Any], settings: Settings) -> None:
        self.db = db
        self.chunks_coll = db["document_chunks"]
        self.doc_repo = DocumentRepository(db)
        self.settings = settings

    async def validate_index_compatibility(self, owner_id: str, project_id: str) -> None:
        sample = await self.chunks_coll.find_one(
            {"owner_id": owner_id, "project_id": project_id},
            {"embedding_model": 1, "dimension": 1},
        )
        if sample is None:
            return
        if (
            sample.get("dimension") != self.settings.embedding_dimension
            or sample.get("embedding_model") != self.settings.embedding_model
        ):
            raise BadRequestError(
                "Stored chunk embeddings do not match configured embedding model/dimension; "
                "please reprocess documents.",
                code="embedding_mismatch",
            )

    async def _dense_search(
        self,
        owner_id: str,
        project_id: str,
        query_vector: list[float],
        limit: int,
    ) -> list[tuple[dict[str, Any], float, int]]:
        pipeline: list[dict[str, Any]] = [
            {
                "$vectorSearch": {
                    "index": VECTOR_INDEX_NAME,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": max(limit * 10, 50),
                    "limit": limit,
                    "filter": {
                        "owner_id": owner_id,
                        "project_id": project_id,
                    },
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "owner_id": 1,
                    "project_id": 1,
                    "document_id": 1,
                    "filename": 1,
                    "chunk_index": 1,
                    "content": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        try:
            cursor = await self.chunks_coll.aggregate(pipeline)
            docs = [doc async for doc in cursor]
            if not docs:
                return await self._dense_search_local(owner_id, project_id, query_vector, limit)
            return [
                (doc, float(doc.get("score", 0.0)), idx)
                for idx, doc in enumerate(docs, start=1)
            ]
        except OperationFailure as exc:
            # Standard local MongoDB (non-Atlas) does not support $vectorSearch,
            # and Atlas Local may still be in INITIAL_SYNC right after index creation.
            msg = str(exc)
            if (
                exc.code in {6047401, 40324, 59}
                or "vectorSearch" in msg
                or "INITIAL_SYNC" in msg
                or "cannot query vector index" in msg
            ):
                return await self._dense_search_local(owner_id, project_id, query_vector, limit)
            raise

    async def _dense_search_local(
        self,
        owner_id: str,
        project_id: str,
        query_vector: list[float],
        limit: int,
    ) -> list[tuple[dict[str, Any], float, int]]:
        chunks = await self.doc_repo.list_project_chunks(owner_id, project_id)
        if not chunks:
            return []
        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return []
        scored: list[tuple[dict[str, Any], float]] = []
        for chunk in chunks:
            emb = chunk.get("embedding")
            if not isinstance(emb, list) or len(emb) != len(query_vector):
                continue
            v_arr = np.asarray(emb, dtype=np.float32)
            v_norm = float(np.linalg.norm(v_arr))
            if v_norm == 0.0:
                continue
            sim = float(np.dot(q_arr, v_arr) / (q_norm * v_norm))
            scored.append((chunk, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            (doc, score, idx)
            for idx, (doc, score) in enumerate(scored[:limit], start=1)
        ]

    async def retrieve(
        self,
        *,
        owner_id: str,
        project_id: str,
        query: str,
        mode: RetrievalMode,
        top_k: int,
        similarity_threshold: float,
        embedder: EmbeddingProvider,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        await self.validate_index_compatibility(owner_id, project_id)

        candidate_k = top_k if mode != "hybrid" else min(top_k * 2, 40)
        dense_results: list[tuple[dict[str, Any], float, int]] = []
        bm25_results: list[tuple[dict[str, Any], float, int]] = []

        if mode in {"dense", "hybrid"}:
            vec = query_vector if query_vector is not None else await embedder.embed_query(query)
            dense_results = await self._dense_search(owner_id, project_id, vec, candidate_k)
            if similarity_threshold > 0.0:
                dense_results = [
                    (c, s, r) for c, s, r in dense_results if s >= similarity_threshold
                ]

        if mode in {"bm25", "hybrid"}:
            project_chunks = await self.doc_repo.list_project_chunks(owner_id, project_id)
            bm25_results = bm25_manager.search(project_id, project_chunks, query, candidate_k)

        if mode == "dense":
            return [
                self._to_retrieved(
                    chunk=c,
                    dense_rank=rank,
                    bm25_rank=None,
                    fused_score=round(score, 4),
                    dense_score=score,
                    bm25_score=None,
                )
                for c, score, rank in dense_results[:top_k]
            ]

        if mode == "bm25":
            return [
                self._to_retrieved(
                    chunk=c,
                    dense_rank=None,
                    bm25_rank=rank,
                    fused_score=round(score, 4),
                    dense_score=None,
                    bm25_score=score,
                )
                for c, score, rank in bm25_results[:top_k]
            ]

        fused = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=top_k,
            k=60,
        )
        return [
            self._to_retrieved(
                chunk=item["chunk"],
                dense_rank=item["dense_rank"],
                bm25_rank=item["bm25_rank"],
                fused_score=round(float(item["fused_score"]), 4),
                dense_score=item["dense_score"],
                bm25_score=item["bm25_score"],
            )
            for item in fused
        ]

    @staticmethod
    def _to_retrieved(
        *,
        chunk: dict[str, Any],
        dense_rank: int | None,
        bm25_rank: int | None,
        fused_score: float,
        dense_score: float | None,
        bm25_score: float | None,
    ) -> RetrievedChunk:
        meta = chunk.get("metadata") or {}
        page = meta.get("page")
        return RetrievedChunk(
            chunk_id=str(chunk["_id"]),
            document_id=str(chunk["document_id"]),
            filename=str(chunk.get("filename", "document")),
            page=int(page) if isinstance(page, int) else None,
            content=str(chunk["content"]),
            dense_rank=dense_rank,
            bm25_rank=bm25_rank,
            fused_score=fused_score,
            dense_score=dense_score,
            bm25_score=bm25_score,
            chunk_index=int(chunk.get("chunk_index", 0)),
        )
