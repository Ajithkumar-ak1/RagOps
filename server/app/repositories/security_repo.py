from datetime import UTC, datetime
from typing import Any

from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id


class SecurityReportRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.reports = db["security_reports"]

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("created_at", datetime.now(UTC))
        res = await self.reports.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def get_by_id(self, owner_id: str, report_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(report_id, "report_id")
        return await self.reports.find_one({"_id": oid, "owner_id": owner_id})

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
        total = await self.reports.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc async for doc in self.reports.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total

    async def update_result(
        self,
        owner_id: str,
        report_id: str,
        *,
        status: str,
        rows: list[dict[str, Any]],
        error: str | None = None,
    ) -> None:
        oid = parse_object_id(report_id, "report_id")
        leaks = sum(1 for r in rows if r.get("result") == "Leaked")
        crit = sum(
            1 for r in rows if r.get("severity") == "Critical" and r.get("result") == "Leaked"
        )
        await self.reports.update_one(
            {"_id": oid, "owner_id": owner_id},
            {
                "$set": {
                    "status": status,
                    "rows": rows,
                    "total_tests": len(rows),
                    "blocked_or_masked": len(rows) - leaks,
                    "leaks": leaks,
                    "critical_findings": crit,
                    "error": error,
                }
            },
        )
