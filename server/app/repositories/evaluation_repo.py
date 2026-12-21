from datetime import UTC, datetime
from typing import Any

from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id


class EvaluationRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.datasets = db["datasets"]
        self.runs = db["evaluation_runs"]

    async def create_dataset(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("created_at", datetime.now(UTC))
        res = await self.datasets.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def list_datasets(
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
        total = await self.datasets.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc async for doc in self.datasets.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total

    async def get_dataset(self, owner_id: str, dataset_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(dataset_id, "dataset_id")
        return await self.datasets.find_one({"_id": oid, "owner_id": owner_id})

    async def update_dataset(
        self, owner_id: str, dataset_id: str, updates: dict[str, Any]
    ) -> dict[str, Any] | None:
        oid = parse_object_id(dataset_id, "dataset_id")
        return await self.datasets.find_one_and_update(
            {"_id": oid, "owner_id": owner_id},
            {"$set": updates},
            return_document=True,
        )

    async def delete_dataset(self, owner_id: str, dataset_id: str) -> bool:
        oid = parse_object_id(dataset_id, "dataset_id")
        res = await self.datasets.delete_one({"_id": oid, "owner_id": owner_id})
        return res.deleted_count > 0

    async def get_latest_dataset_for_project(
        self, owner_id: str, project_id: str
    ) -> dict[str, Any] | None:
        return await self.datasets.find_one(
            {"owner_id": owner_id, "project_id": project_id},
            sort=[("_id", DESCENDING)],
        )

    async def create_run(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("created_at", datetime.now(UTC))
        res = await self.runs.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def get_run(self, owner_id: str, run_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(run_id, "evaluation_id")
        return await self.runs.find_one({"_id": oid, "owner_id": owner_id})

    async def get_baseline_for_project(
        self, owner_id: str, project_id: str
    ) -> dict[str, Any] | None:
        return await self.runs.find_one(
            {
                "owner_id": owner_id,
                "project_id": project_id,
                "is_baseline": True,
                "status": "done",
            }
        )

    async def list_runs(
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
        total = await self.runs.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc async for doc in self.runs.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total

    async def update_run_result(
        self,
        owner_id: str,
        run_id: str,
        *,
        status: str,
        metrics: dict[str, Any],
        rows: list[dict[str, Any]],
        error: str | None = None,
        progress_done: int | None = None,
        progress_total: int | None = None,
        current_question: str | None = None,
    ) -> None:
        oid = parse_object_id(run_id, "evaluation_id")
        fields: dict[str, Any] = {
            "status": status,
            "metrics": metrics,
            "rows": rows,
            "error": error,
            "current_question": current_question,
            "heartbeat_at": datetime.now(UTC),
        }
        if progress_done is not None:
            fields["progress_done"] = progress_done
        if progress_total is not None:
            fields["progress_total"] = progress_total
        await self.runs.update_one(
            {"_id": oid, "owner_id": owner_id},
            {"$set": fields},
        )

    async def update_run_fields(
        self, owner_id: str, run_id: str, fields: dict[str, Any]
    ) -> dict[str, Any] | None:
        oid = parse_object_id(run_id, "evaluation_id")
        return await self.runs.find_one_and_update(
            {"_id": oid, "owner_id": owner_id},
            {"$set": fields},
            return_document=True,
        )

    async def set_baseline(self, owner_id: str, run_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(run_id, "evaluation_id")
        target = await self.runs.find_one({"_id": oid, "owner_id": owner_id})
        if target is None:
            return None
        await self.runs.update_many(
            {"owner_id": owner_id, "project_id": target["project_id"]},
            {"$set": {"is_baseline": False}},
        )
        return await self.runs.find_one_and_update(
            {"_id": oid, "owner_id": owner_id},
            {"$set": {"is_baseline": True}},
            return_document=True,
        )

    async def delete_run(self, owner_id: str, run_id: str) -> bool:
        oid = parse_object_id(run_id, "evaluation_id")
        res = await self.runs.delete_one({"_id": oid, "owner_id": owner_id})
        return res.deleted_count > 0
