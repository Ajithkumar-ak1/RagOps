from datetime import UTC, datetime
from typing import Any

from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id


class ExperimentRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.experiments = db["experiments"]

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("created_at", datetime.now(UTC))
        res = await self.experiments.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def list_by_owner(
        self,
        owner_id: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        filt: dict[str, Any] = {"owner_id": owner_id}
        if project_id:
            filt["project_id"] = project_id
        total = await self.experiments.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc
            async for doc in self.experiments.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total

    async def get_many_by_ids(
        self, owner_id: str, ids: list[str]
    ) -> list[dict[str, Any]]:
        oids = [parse_object_id(eid, "experiment_id") for eid in ids]
        cursor = self.experiments.find({"_id": {"$in": oids}, "owner_id": owner_id})
        return [doc async for doc in cursor]

    async def update_progress(
        self,
        owner_id: str,
        experiment_id: str,
        *,
        progress_done: int,
        progress_total: int,
        current_step: str,
    ) -> None:
        oid = parse_object_id(experiment_id, "experiment_id")
        await self.experiments.update_one(
            {"_id": oid, "owner_id": owner_id},
            {
                "$set": {
                    "progress_done": progress_done,
                    "progress_total": progress_total,
                    "current_step": current_step,
                }
            },
        )

    async def update_result(
        self,
        owner_id: str,
        experiment_id: str,
        *,
        status: str,
        faithfulness: float = 0.0,
        answer_relevancy: float = 0.0,
        context_recall: float = 0.0,
        avg_latency_ms: int = 0,
        avg_tokens: int = 0,
        progress_done: int | None = None,
        progress_total: int | None = None,
        current_step: str | None = None,
        error: str | None = None,
    ) -> None:
        oid = parse_object_id(experiment_id, "experiment_id")
        updates: dict[str, Any] = {
            "status": status,
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_recall": context_recall,
            "avg_latency_ms": avg_latency_ms,
            "avg_tokens": avg_tokens,
            "error": error,
        }
        if progress_done is not None:
            updates["progress_done"] = progress_done
        if progress_total is not None:
            updates["progress_total"] = progress_total
        if current_step is not None:
            updates["current_step"] = current_step
        await self.experiments.update_one(
            {"_id": oid, "owner_id": owner_id},
            {"$set": updates},
        )

    async def delete_by_id(self, owner_id: str, experiment_id: str) -> bool:
        oid = parse_object_id(experiment_id, "experiment_id")
        res = await self.experiments.delete_one({"_id": oid, "owner_id": owner_id})
        return res.deleted_count > 0
