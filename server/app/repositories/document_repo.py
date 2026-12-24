from datetime import UTC, datetime
from typing import Any

from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.security import parse_object_id


class DocumentRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.documents = db["documents"]
        self.chunks = db["document_chunks"]

    async def count_by_project(self, owner_id: str, project_id: str) -> int:
        return await self.documents.count_documents(
            {"owner_id": owner_id, "project_id": project_id}
        )

    async def create_document(
        self,
        *,
        owner_id: str,
        project_id: str,
        filename: str,
        stored_name: str,
        file_type: str,
        size: int,
        gridfs_id: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        doc: dict[str, Any] = {
            "owner_id": owner_id,
            "project_id": project_id,
            "filename": filename,
            "stored_name": stored_name,
            "gridfs_id": gridfs_id,
            "file_type": file_type,
            "size": size,
            "status": "queued",
            "chunk_count": 0,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        res = await self.documents.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def list_by_project(
        self, owner_id: str, project_id: str, *, limit: int = 50, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        filt: dict[str, Any] = {"owner_id": owner_id, "project_id": project_id}
        total = await self.documents.count_documents(filt)
        if cursor:
            filt["_id"] = {"$lt": parse_object_id(cursor, "cursor")}
        rows = [
            doc
            async for doc in self.documents.find(filt).sort("_id", DESCENDING).limit(limit + 1)
        ]
        next_cursor: str | None = None
        if len(rows) > limit:
            rows = rows[:limit]
            next_cursor = str(rows[-1]["_id"])
        return rows, next_cursor, total

    async def get_by_id(self, owner_id: str, document_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(document_id, "document_id")
        return await self.documents.find_one({"_id": oid, "owner_id": owner_id})

    async def update_status(
        self,
        owner_id: str,
        document_id: str,
        *,
        status: str,
        chunk_count: int | None = None,
        error: str | None = None,
    ) -> None:
        oid = parse_object_id(document_id, "document_id")
        updates: dict[str, Any] = {"status": status, "updated_at": datetime.now(UTC)}
        if chunk_count is not None:
            updates["chunk_count"] = chunk_count
        updates["error"] = error
        await self.documents.update_one(
            {"_id": oid, "owner_id": owner_id},
            {"$set": updates},
        )

    async def mark_project_docs_queued(self, owner_id: str, project_id: str) -> list[str]:
        now = datetime.now(UTC)
        docs = [
            str(d["_id"])
            async for d in self.documents.find(
                {"owner_id": owner_id, "project_id": project_id}, {"_id": 1}
            )
        ]
        if docs:
            await self.documents.update_many(
                {"owner_id": owner_id, "project_id": project_id},
                {"$set": {"status": "queued", "updated_at": now}},
            )
        return docs

    async def delete_document(self, owner_id: str, document_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(document_id, "document_id")
        deleted = await self.documents.find_one_and_delete(
            {"_id": oid, "owner_id": owner_id}
        )
        if deleted is None:
            return None
        await self.chunks.delete_many({"owner_id": owner_id, "document_id": document_id})
        return dict(deleted)

    async def delete_chunks_for_document(self, owner_id: str, document_id: str) -> None:
        await self.chunks.delete_many({"owner_id": owner_id, "document_id": document_id})

    async def delete_stale_chunks(
        self, owner_id: str, document_id: str, chunking_hash: str
    ) -> None:
        await self.chunks.delete_many(
            {
                "owner_id": owner_id,
                "document_id": document_id,
                "chunking_hash": {"$ne": chunking_hash},
            }
        )

    async def get_existing_chunk_indices(
        self, owner_id: str, document_id: str, chunking_hash: str
    ) -> set[int]:
        cursor = self.chunks.find(
            {
                "owner_id": owner_id,
                "document_id": document_id,
                "chunking_hash": chunking_hash,
            },
            {"chunk_index": 1},
        )
        return {int(doc["chunk_index"]) async for doc in cursor}

    async def insert_chunks(self, chunk_docs: list[dict[str, Any]]) -> None:
        if chunk_docs:
            await self.chunks.insert_many(chunk_docs)

    async def list_project_chunks(self, owner_id: str, project_id: str) -> list[dict[str, Any]]:
        cursor = self.chunks.find(
            {"owner_id": owner_id, "project_id": project_id}
        ).sort([("document_id", ASCENDING), ("chunk_index", ASCENDING)])
        return [doc async for doc in cursor]

    async def count_project_chunks(self, owner_id: str, project_id: str) -> int:
        return await self.chunks.count_documents(
            {"owner_id": owner_id, "project_id": project_id}
        )
