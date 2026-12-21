import re
from datetime import UTC, datetime
from typing import Any

from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id


class TraceRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.traces = db["traces"]

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("created_at", datetime.now(UTC))
        res = await self.traces.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def get_by_id(self, owner_id: str, trace_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(trace_id, "trace_id")
        return await self.traces.find_one({"_id": oid, "owner_id": owner_id})

    async def delete_by_id(self, owner_id: str, trace_id: str) -> bool:
        oid = parse_object_id(trace_id, "trace_id")
        res = await self.traces.delete_one({"_id": oid, "owner_id": owner_id})
        return res.deleted_count > 0

    async def list_traces(
        self,
        owner_id: str,
        *,
        project_id: str | None = None,
        status: str | None = None,
        provider: str | None = None,
        q: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        filt: dict[str, Any] = {"owner_id": owner_id}
        if project_id:
            filt["project_id"] = project_id
        if status and status != "all":
            filt["status"] = status
        if provider:
            filt["provider"] = {"$regex": re.escape(provider), "$options": "i"}
        if q:
            filt["question"] = {"$regex": re.escape(q), "$options": "i"}
        if date_from or date_to:
            date_filt: dict[str, Any] = {}
            if date_from:
                date_filt["$gte"] = date_from
            if date_to:
                date_filt["$lte"] = date_to
            filt["created_at"] = date_filt

        total = await self.traces.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}

        rows = [
            doc async for doc in self.traces.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total
