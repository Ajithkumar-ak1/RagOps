from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id
from app.schemas.pipeline import PipelineConfig


class ProjectRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.db = db
        self.projects = db["projects"]
        self.pipelines = db["pipelines"]
        self.documents = db["documents"]

    async def create(
        self, owner_id: str, name: str, *, default_model: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        now = datetime.now(UTC)
        proj_doc: dict[str, Any] = {
            "owner_id": owner_id,
            "name": name,
            "current_pipeline_version": 1,
            "created_at": now,
            "updated_at": now,
        }
        res = await self.projects.insert_one(proj_doc)
        proj_doc["_id"] = res.inserted_id
        project_id = str(res.inserted_id)

        default_cfg = (
            PipelineConfig(model=default_model) if default_model else PipelineConfig()
        )
        pipe_doc: dict[str, Any] = {
            "owner_id": owner_id,
            "project_id": project_id,
            "version": 1,
            "config": default_cfg.model_dump(),
            "created_at": now,
        }
        pipe_res = await self.pipelines.insert_one(pipe_doc)
        pipe_doc["_id"] = pipe_res.inserted_id
        return proj_doc, pipe_doc

    async def list_by_owner(
        self, owner_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        filt: dict[str, Any] = {"owner_id": owner_id}
        total = await self.projects.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc
            async for doc in self.projects.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total

    async def get_by_id(self, owner_id: str, project_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(project_id, "project_id")
        return await self.projects.find_one({"_id": oid, "owner_id": owner_id})

    async def update_name(
        self, owner_id: str, project_id: str, name: str
    ) -> dict[str, Any] | None:
        oid = parse_object_id(project_id, "project_id")
        return await self.projects.find_one_and_update(
            {"_id": oid, "owner_id": owner_id},
            {"$set": {"name": name, "updated_at": datetime.now(UTC)}},
            return_document=True,
        )

    async def delete_with_cascade(
        self, owner_id: str, project_id: str
    ) -> list[dict[str, Any]] | None:
        oid = parse_object_id(project_id, "project_id")
        deleted = await self.projects.find_one_and_delete({"_id": oid, "owner_id": owner_id})
        if deleted is None:
            return None

        file_refs: list[dict[str, Any]] = [
            {"stored_name": doc.get("stored_name"), "gridfs_id": doc.get("gridfs_id")}
            async for doc in self.documents.find(
                {"owner_id": owner_id, "project_id": project_id},
                {"stored_name": 1, "gridfs_id": 1},
            )
        ]
        for coll_name in (
            "pipelines",
            "documents",
            "document_chunks",
            "traces",
            "datasets",
            "experiments",
            "evaluation_runs",
            "security_reports",
        ):
            await self.db[coll_name].delete_many(
                {"owner_id": owner_id, "project_id": project_id}
            )
        return file_refs

    async def get_doc_counts(self, owner_id: str, project_id: str) -> tuple[int, int, int]:
        total = await self.documents.count_documents(
            {"owner_id": owner_id, "project_id": project_id}
        )
        ready = await self.documents.count_documents(
            {"owner_id": owner_id, "project_id": project_id, "status": "ready"}
        )
        processing = await self.documents.count_documents(
            {
                "owner_id": owner_id,
                "project_id": project_id,
                "status": {"$in": ["queued", "processing"]},
            }
        )
        return total, ready, processing

    async def get_current_pipeline(
        self, owner_id: str, project_id: str
    ) -> dict[str, Any] | None:
        return await self.pipelines.find_one(
            {"owner_id": owner_id, "project_id": project_id},
            sort=[("version", DESCENDING)],
        )

    async def get_pipeline_version(
        self, owner_id: str, project_id: str, version: int
    ) -> dict[str, Any] | None:
        return await self.pipelines.find_one(
            {"owner_id": owner_id, "project_id": project_id, "version": version}
        )

    async def create_pipeline_version(
        self, owner_id: str, project_id: str, config: PipelineConfig
    ) -> dict[str, Any] | None:
        oid: ObjectId = parse_object_id(project_id, "project_id")
        latest = await self.get_current_pipeline(owner_id, project_id)
        if latest is None:
            return None
        new_version = int(latest["version"]) + 1
        now = datetime.now(UTC)
        pipe_doc: dict[str, Any] = {
            "owner_id": owner_id,
            "project_id": project_id,
            "version": new_version,
            "config": config.model_dump(),
            "created_at": now,
        }
        res = await self.pipelines.insert_one(pipe_doc)
        pipe_doc["_id"] = res.inserted_id
        await self.projects.update_one(
            {"_id": oid, "owner_id": owner_id},
            {"$set": {"current_pipeline_version": new_version, "updated_at": now}},
        )
        return pipe_doc

    async def list_pipeline_versions(
        self, owner_id: str, project_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        filt: dict[str, Any] = {"owner_id": owner_id, "project_id": project_id}
        total = await self.pipelines.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc
            async for doc in self.pipelines.find(filt).sort("version", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total
