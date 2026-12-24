from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.common import StrictBaseModel
from app.schemas.pipeline import PipelineConfig, RetrievalMode

ExperimentStatus = Literal["running", "done", "failed"]


class ExperimentCreate(StrictBaseModel):
    project_id: str
    name: str | None = Field(default=None, min_length=1, max_length=120)
    config: PipelineConfig | None = None
    dataset_id: str | None = None


class ExperimentSweepRequest(StrictBaseModel):
    project_id: str
    chunk_sizes: list[int] = Field(..., min_length=1, max_length=4)
    retrieval_modes: list[RetrievalMode] = Field(..., min_length=1, max_length=3)
    top_ks: list[int] = Field(default_factory=lambda: [5], min_length=1, max_length=4)
    dataset_id: str | None = None

    @model_validator(mode="after")
    def validate_grid(self) -> "ExperimentSweepRequest":
        for cs in self.chunk_sizes:
            if not (128 <= cs <= 2048):
                raise ValueError("Each chunk_size must be between 128 and 2048")
        for tk in self.top_ks:
            if not (1 <= tk <= 20):
                raise ValueError("Each top_k must be between 1 and 20")
        total = len(self.chunk_sizes) * len(self.retrieval_modes) * len(self.top_ks)
        if total > 12:
            raise ValueError(f"Sweep grid has {total} runs; maximum allowed is 12")
        return self


class ExperimentResponse(BaseModel):
    id: str
    project_id: str
    name: str
    pipeline_version: int
    config: PipelineConfig
    dataset_id: str | None = None
    dataset_name: str | None = None
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_recall: float = 0.0
    avg_latency_ms: int = 0
    avg_tokens: int = 0
    status: ExperimentStatus
    progress_done: int = 0
    progress_total: int = 0
    current_step: str | None = None
    error: str | None = None
    created_at: datetime


class ExperimentRunAccepted(BaseModel):
    experiments: list[ExperimentResponse]
    job_id: str
