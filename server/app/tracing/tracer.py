import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageRecord:
    name: str
    status: str  # "ok" | "warn" | "error" | "skipped"
    start_ms: int
    duration_ms: int
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "start_ms": self.start_ms,
            "duration_ms": self.duration_ms,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "error": self.error,
        }


class PipelineTracer:
    def __init__(self) -> None:
        self._pipeline_start = time.perf_counter()
        self.stages: list[StageRecord] = []

    def now_ms(self) -> int:
        return int((time.perf_counter() - self._pipeline_start) * 1000)

    def add_stage(
        self,
        *,
        name: str,
        status: str,
        start_ms: int,
        duration_ms: int,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        self.stages.append(
            StageRecord(
                name=name,
                status=status,
                start_ms=start_ms,
                duration_ms=max(0, duration_ms),
                inputs=inputs or {},
                outputs=outputs or {},
                error=error,
            )
        )

    def total_ms(self) -> int:
        return max(1, self.now_ms())
