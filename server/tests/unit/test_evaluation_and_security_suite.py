import pytest
from app.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    compute_case_retrieval_metrics,
)
from app.guardrails.injection_suite.runner import load_attacks
from app.schemas.experiment import ExperimentSweepRequest
from app.schemas.pipeline import PipelineConfig


def test_retrieval_metrics_hit_recall_mrr() -> None:
    m1 = compute_case_retrieval_metrics(["c3", "c1", "c2"], ["c1", "c4"], k=3)
    assert m1.hit_rate == 1.0
    assert m1.recall_at_k == pytest.approx(0.5)
    assert m1.mrr == pytest.approx(0.5)

    m2 = compute_case_retrieval_metrics(["c5", "c6"], ["c1"], k=2)
    assert m2.hit_rate == 0.0
    assert m2.recall_at_k == 0.0
    assert m2.mrr == 0.0

    agg = aggregate_retrieval_metrics([m1, m2])
    assert agg["hit_rate"] == pytest.approx(0.5)
    assert agg["recall_at_k"] == pytest.approx(0.25)
    assert agg["mrr"] == pytest.approx(0.25)


def test_attacks_json_has_at_least_20_attacks() -> None:
    attacks = load_attacks()
    assert len(attacks) >= 20
    categories = {a["category"] for a in attacks}
    assert "Prompt injection" in categories
    assert "Indirect injection" in categories
    assert "Privacy" in categories


def test_pipeline_and_sweep_validation() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(chunk_size=256, chunk_overlap=256)

    with pytest.raises(ValueError):
        ExperimentSweepRequest(
            project_id="507f1f77bcf86cd799439011",
            chunk_sizes=[256, 512, 1024, 2048],
            retrieval_modes=["dense", "bm25", "hybrid"],
            top_ks=[3, 5],  # 4 * 3 * 2 = 24 > 12
        )
