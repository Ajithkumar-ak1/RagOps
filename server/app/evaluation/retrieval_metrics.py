from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalCaseMetrics:
    hit_rate: float
    recall_at_k: float
    mrr: float


def compute_case_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> RetrievalCaseMetrics:
    if not relevant_ids:
        return RetrievalCaseMetrics(hit_rate=0.0, recall_at_k=0.0, mrr=0.0)

    rel_set = set(relevant_ids)
    top_k_ids = retrieved_ids[:k]

    hit = 1.0 if any(cid in rel_set for cid in top_k_ids) else 0.0
    matched = sum(1 for cid in set(top_k_ids) if cid in rel_set)
    recall = matched / len(rel_set)

    reciprocal_rank = 0.0
    for idx, cid in enumerate(top_k_ids, start=1):
        if cid in rel_set:
            reciprocal_rank = 1.0 / idx
            break

    return RetrievalCaseMetrics(
        hit_rate=round(hit, 4),
        recall_at_k=round(recall, 4),
        mrr=round(reciprocal_rank, 4),
    )


def aggregate_retrieval_metrics(cases: list[RetrievalCaseMetrics]) -> dict[str, float]:
    if not cases:
        return {"hit_rate": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
    n = len(cases)
    return {
        "hit_rate": round(sum(c.hit_rate for c in cases) / n, 4),
        "recall_at_k": round(sum(c.recall_at_k for c in cases) / n, 4),
        "mrr": round(sum(c.mrr for c in cases) / n, 4),
    }
