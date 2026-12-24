from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.common import StrictBaseModel

TraceStatus = Literal["ok", "warn", "bad"]


class QueryRequest(StrictBaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    pipeline_version: int | None = Field(default=None, ge=1)


class CitationSchema(BaseModel):
    chunk_id: str
    document_name: str
    chunk_index: int = 0
    page_or_index: int | str = 0


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationSchema]
    trace_id: str
    provider: str
    latency_ms: int
    status: TraceStatus


class TraceStageSchema(BaseModel):
    name: str
    status: str
    start_ms: int
    duration_ms: int
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class TraceChunkSchema(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str = ""
    chunk_index: int = 0
    source: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_score: float
    text: str


class TraceSummaryResponse(BaseModel):
    id: str
    project_id: str
    pipeline_version: int
    question: str
    status: TraceStatus
    provider: str
    model: str
    latency_ms: int
    retrieval_mode: str
    total_tokens: int
    fallback_used: bool
    created_at: datetime


class PIIDetectionSchema(BaseModel):
    source: str = ""
    entity_type: str
    start: int
    end: int
    score: float
    recognizer_name: str = ""
    masked_text: str = ""


class TraceDetailResponse(TraceSummaryResponse):
    answer: str
    citations: list[CitationSchema]
    prompt_tokens: int
    completion_tokens: int
    fallback_reason: str | None = None
    pii_entity_counts: dict[str, int] = Field(default_factory=dict)
    pii_detections: list[PIIDetectionSchema] = Field(default_factory=list)
    redacted_prompt: str
    config_snapshot: dict[str, Any] | None = None
    stages: list[TraceStageSchema]
    chunks: list[TraceChunkSchema]
    error: str | None = None
