from typing import Any


def reciprocal_rank_fusion(
    *,
    dense_results: list[tuple[dict[str, Any], float, int]],
    bm25_results: list[tuple[dict[str, Any], float, int]],
    top_k: int,
    k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse dense and BM25 ranked lists using Reciprocal Rank Fusion (k=60)."""
    by_id: dict[str, dict[str, Any]] = {}

    for chunk, score, rank in dense_results:
        cid = str(chunk["_id"])
        entry = by_id.setdefault(
            cid,
            {
                "chunk": chunk,
                "dense_rank": None,
                "bm25_rank": None,
                "dense_score": None,
                "bm25_score": None,
                "fused_score": 0.0,
            },
        )
        entry["dense_rank"] = rank
        entry["dense_score"] = score
        entry["fused_score"] += 1.0 / (k + rank)

    for chunk, score, rank in bm25_results:
        cid = str(chunk["_id"])
        entry = by_id.setdefault(
            cid,
            {
                "chunk": chunk,
                "dense_rank": None,
                "bm25_rank": None,
                "dense_score": None,
                "bm25_score": None,
                "fused_score": 0.0,
            },
        )
        entry["bm25_rank"] = rank
        entry["bm25_score"] = score
        entry["fused_score"] += 1.0 / (k + rank)

    ranked = sorted(by_id.values(), key=lambda x: float(x["fused_score"]), reverse=True)
    return ranked[:top_k]
