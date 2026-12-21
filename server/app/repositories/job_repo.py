from datetime import UTC, datetime, timedelta
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id


class JobRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.jobs = db["jobs"]

    async def create(
        self,
        *,
        owner_id: str,
        job_type: str,
        result_ref: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        doc: dict[str, Any] = {
            "owner_id": owner_id,
            "type": job_type,
            "status": "queued",
            "progress": 0,
            "error": None,
            "result_ref": result_ref,
            "created_at": now,
            "updated_at": now,
        }
        res = await self.jobs.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def get_by_id(self, owner_id: str, job_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(job_id, "job_id")
        return await self.jobs.find_one({"_id": oid, "owner_id": owner_id})

    async def update_status(
        self,
        owner_id: str,
        job_id: str,
        *,
        status: str,
        progress: int | None = None,
        error: str | None = None,
        result_ref: dict[str, Any] | None = None,
    ) -> None:
        oid = parse_object_id(job_id, "job_id")
        updates: dict[str, Any] = {"status": status, "updated_at": datetime.now(UTC)}
        if progress is not None:
            updates["progress"] = progress
        if error is not None:
            updates["error"] = error
        if result_ref is not None:
            updates["result_ref"] = result_ref
        await self.jobs.update_one(
            {"_id": oid, "owner_id": owner_id},
            {"$set": updates},
        )

    async def recover_stale_runs(
        self, db: AsyncDatabase[Any], *, stale_after_seconds: int = 120
    ) -> int:
        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=stale_after_seconds)
        reason = "Evaluation heartbeat expired (>2m) or interrupted by restart"
        res = await db["evaluation_runs"].update_many(
            {
                "status": "running",
                "$or": [
                    {"heartbeat_at": {"$lt": cutoff}},
                    {"heartbeat_at": None, "created_at": {"$lt": cutoff}},
                ],
            },
            {
                "$set": {
                    "status": "failed",
                    "error": reason,
                    "current_question": None,
                }
            },
        )
        return int(res.modified_count)

    async def recover_stuck_jobs(
        self, db: AsyncDatabase[Any], *, stale_after_seconds: int = 120
    ) -> int:
        now = datetime.now(UTC)
        reason = "Interrupted by server restart"
        res = await self.jobs.update_many(
            {"status": {"$in": ["queued", "running"]}},
            {"$set": {"status": "failed", "error": reason, "updated_at": now}},
        )
        await db["documents"].update_many(
            {"status": {"$in": ["queued", "processing"]}},
            {"$set": {"status": "failed", "error": reason, "updated_at": now}},
        )
        for coll_name in ("experiments", "security_reports"):
            await db[coll_name].update_many(
                {"status": "running"},
                {"$set": {"status": "failed", "error": reason}},
            )
        stale_evals = await self.recover_stale_runs(
            db, stale_after_seconds=stale_after_seconds
        )
        return int(res.modified_count) + stale_evals
