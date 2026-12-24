from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import StrictBaseModel
from app.schemas.pipeline import PipelineConfig
from app.schemas.trace import PIIDetectionSchema

EvalStatus = Literal["running", "partial", "done", "failed"]
BaselineComparisonStatus = Literal["passed", "regressed", "no_baseline"]
RagasMetricName = Literal[
    "faithfulness",
    "answer_relevancy",
    "key_fact_recall",
    "context_precision",
    "context_recall",
]


class TestCaseInput(StrictBaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    reference_answer: str | None = Field(default=None, max_length=4000)
    reference_chunk_ids: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    expected_behavior: str = Field(default="answer", max_length=40)
    category: str | None = Field(default=None, max_length=80)


class DatasetCreate(StrictBaseModel):
    project_id: str
    name: str = Field(..., min_length=1, max_length=120)
    test_cases: list[TestCaseInput] = Field(..., min_length=1, max_length=500)


class DatasetUpdate(StrictBaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    test_cases: list[TestCaseInput] | None = Field(default=None, min_length=1, max_length=500)


class DatasetGenerateRequest(StrictBaseModel):
    project_id: str
    name: str = Field(default="Generated QA Dataset", min_length=1, max_length=120)
    count: int = Field(default=6, ge=1, le=20)


class DatasetResponse(BaseModel):
    id: str
    project_id: str
    name: str
    test_cases: list[TestCaseInput]
    created_at: datetime


class EvaluationRunRequest(StrictBaseModel):
    project_id: str
    dataset_id: str | None = None
    auto_generate: bool = False
    pipeline_version: int | None = Field(default=None, ge=1)
    sample_size: int | None = Field(default=None, ge=1, le=500)
    categories: list[str] | None = None
    metrics: list[RagasMetricName] | None = None
    include_rule_faithfulness: bool = False


class EvaluationEstimateRequest(StrictBaseModel):
    project_id: str
    dataset_id: str | None = None
    sample_size: int | None = Field(default=None, ge=1, le=500)
    categories: list[str] | None = None
    metrics: list[RagasMetricName] | None = None
    pipeline_version: int | None = Field(default=None, ge=1)
    include_rule_faithfulness: bool = False


class EvaluationEstimateResponse(BaseModel):
    questions: int
    answer_questions: int
    safety_questions: int
    estimated_pipeline_calls: int
    estimated_judge_calls: int
    estimated_total_calls: int
    estimated_tokens: int
    provider_rpm: int
    provider_tpm: int
    exceeds_limits: bool
    warning: str | None = None


class LLMCallLog(BaseModel):
    metric: str
    provider: str = ""
    model: str = ""
    attempt: int = 1
    status: str = "ok"
    status_code: int | None = None
    retry_after: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    raw_output: str = ""
    error: str | None = None


class LLMErrorDetail(BaseModel):
    metric: str = ""
    provider: str = ""
    status_code: int | None = None
    retry_after: float | None = None
    raw_message: str = ""


class EvaluationRowResponse(BaseModel):
    question: str
    answer: str = ""
    contexts: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_behavior: str = "answer"
    category: str | None = None
    status: str = "done"
    actual_provider: str = ""
    actual_model: str = ""
    fallback_used: bool = False
    judge_models: list[str] = Field(default_factory=list)
    behavior_passed: bool | None = None
    behavior_reason: str | None = None
    faithfulness: float | None = None
    faithfulness_note: str | None = None
    answer_relevancy: float | None = None
    key_fact_recall: float | None = None
    key_facts_passed: bool | None = None
    is_refusal: bool = False
    retrieval_failure: bool = False
    passed: bool | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    hit_rate: float | None = None
    recall_at_k: float | None = None
    mrr: float | None = None
    llm_calls: int = 0
    call_logs: list[LLMCallLog] = Field(default_factory=list)
    call_breakdown: dict[str, int] = Field(default_factory=dict)
    metric_errors: dict[str, str] = Field(default_factory=dict)
    llm_errors: list[LLMErrorDetail] = Field(default_factory=list)
    pii_detections: list[PIIDetectionSchema] = Field(default_factory=list)
    error: str | None = None


class EvaluationMetricsSummary(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    key_fact_recall: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    answer_quality: float | None = None
    safety_behavior: float | None = None
    refusal_rate: float | None = None
    retrieval_failure_count: int = 0
    incomplete_count: int = 0
    total_llm_calls: int = 0
    call_breakdown: dict[str, int] = Field(default_factory=dict)
    fallback_row_count: int = 0
    actual_models: list[str] = Field(default_factory=list)
    actual_judge_models: list[str] = Field(default_factory=list)
    hit_rate: float | None = None
    recall_at_k: float | None = None
    mrr: float | None = None


class EvaluationRunResponse(BaseModel):
    id: str
    project_id: str
    dataset_id: str | None = None
    dataset_name: str | None = None
    pipeline_version: int
    config: PipelineConfig
    status: EvalStatus
    is_baseline: bool = False
    progress_done: int = 0
    progress_total: int = 0
    current_question: str | None = None
    heartbeat_at: datetime | None = None
    selected_metrics: list[str] = Field(
        default_factory=lambda: ["faithfulness", "answer_relevancy", "key_fact_recall"]
    )
    selected_categories: list[str] = Field(default_factory=list)
    sample_size: int | None = None
    include_rule_faithfulness: bool = False
    metrics: EvaluationMetricsSummary = Field(default_factory=EvaluationMetricsSummary)
    rows: list[EvaluationRowResponse] = Field(default_factory=list)
    delta_faithfulness: float | None = None
    comparison_status: BaselineComparisonStatus = "no_baseline"
    baseline_comparison_warning: str | None = None
    threshold: float = -0.02
    error: str | None = None
    created_at: datetime


class EvaluationRunAccepted(BaseModel):
    evaluation: EvaluationRunResponse
    job_id: str
