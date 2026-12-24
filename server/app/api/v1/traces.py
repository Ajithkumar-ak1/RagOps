from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import UserContext, get_current_user, get_trace_repo
from app.core.exceptions import NotFoundError
from app.repositories.trace_repo import TraceRepository
from app.schemas.common import PaginatedResponse
from app.schemas.trace import (
    CitationSchema,
    PIIDetectionSchema,
    TraceChunkSchema,
    TraceDetailResponse,
    TraceStageSchema,
    TraceSummaryResponse,
)

router = APIRouter(prefix="/traces", tags=["traces"])


def _to_summary(doc: dict[str, Any]) -> TraceSummaryResponse:
    return TraceSummaryResponse(
        id=str(doc["_id"]),
        project_id=doc["project_id"],
        pipeline_version=int(doc.get("pipeline_version", 1)),
        question=doc["question"],
        status=doc["status"],
        provider=doc["provider"],
        model=doc.get("model", ""),
        latency_ms=int(doc["latency_ms"]),
        retrieval_mode=doc.get("retrieval_mode", "hybrid"),
        total_tokens=int(doc.get("total_tokens", 0)),
        fallback_used=bool(doc.get("fallback_used", False)),
        created_at=doc["created_at"],
    )


@router.get("", response_model=PaginatedResponse[TraceSummaryResponse])
async def list_traces(
    project_id: str | None = Query(default=None),
    trace_status: str | None = Query(default=None, alias="status"),
    provider: str | None = Query(default=None),
    q: str | None = Query(default=None),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    current_user: UserContext = Depends(get_current_user),
    repo: TraceRepository = Depends(get_trace_repo),
) -> PaginatedResponse[TraceSummaryResponse]:
    rows, next_cursor, total = await repo.list_traces(
        current_user.id,
        project_id=project_id,
        status=trace_status,
        provider=provider,
        q=q,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        cursor=cursor,
    )
    return PaginatedResponse(
        items=[_to_summary(r) for r in rows],
        next_cursor=next_cursor,
        total=total,
    )


def _normalize_citations(
    raw_citations: list[Any],
    raw_chunks: list[dict[str, Any]],
) -> list[CitationSchema]:
    chunk_map = {str(c.get("chunk_id", "")): c for c in raw_chunks if isinstance(c, dict)}
    out: list[CitationSchema] = []
    for item in raw_citations:
        if isinstance(item, dict):
            out.append(CitationSchema(**item))
        elif isinstance(item, str):
            ch = chunk_map.get(item) or {}
            doc_name = str(ch.get("document_name") or ch.get("source") or "document")
            idx = int(ch.get("chunk_index", 0))
            out.append(
                CitationSchema(
                    chunk_id=item,
                    document_name=doc_name,
                    chunk_index=idx,
                    page_or_index=idx,
                )
            )
    return out


@router.get("/{trace_id}", response_model=TraceDetailResponse)
async def get_trace(
    trace_id: str,
    current_user: UserContext = Depends(get_current_user),
    repo: TraceRepository = Depends(get_trace_repo),
) -> TraceDetailResponse:
    doc = await repo.get_by_id(current_user.id, trace_id)
    if doc is None:
        raise NotFoundError("Trace not found")
    raw_chunks = list(doc.get("chunks", []))
    return TraceDetailResponse(
        id=str(doc["_id"]),
        project_id=doc["project_id"],
        pipeline_version=int(doc.get("pipeline_version", 1)),
        question=doc["question"],
        answer=doc["answer"],
        citations=_normalize_citations(list(doc.get("citations", [])), raw_chunks),
        status=doc["status"],
        provider=doc["provider"],
        model=doc.get("model", ""),
        latency_ms=int(doc["latency_ms"]),
        retrieval_mode=doc.get("retrieval_mode", "hybrid"),
        prompt_tokens=int(doc.get("prompt_tokens", 0)),
        completion_tokens=int(doc.get("completion_tokens", 0)),
        total_tokens=int(doc.get("total_tokens", 0)),
        fallback_used=bool(doc.get("fallback_used", False)),
        fallback_reason=doc.get("fallback_reason"),
        pii_entity_counts=dict(doc.get("pii_entity_counts", {})),
        pii_detections=[
            PIIDetectionSchema(**d) for d in doc.get("pii_detections", []) if isinstance(d, dict)
        ],
        redacted_prompt=doc.get("redacted_prompt", ""),
        config_snapshot=doc.get("config_snapshot"),
        stages=[TraceStageSchema(**s) for s in doc.get("stages", [])],
        chunks=[TraceChunkSchema(**c) for c in doc.get("chunks", [])],
        error=doc.get("error"),
        created_at=doc["created_at"],
    )


@router.delete("/{trace_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_trace(
    trace_id: str,
    current_user: UserContext = Depends(get_current_user),
    repo: TraceRepository = Depends(get_trace_repo),
) -> None:
    deleted = await repo.delete_by_id(current_user.id, trace_id)
    if not deleted:
        raise NotFoundError("Trace not found")
