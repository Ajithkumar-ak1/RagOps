from typing import Any

from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.operations import SearchIndexModel

from app.core.logging import get_logger

logger = get_logger(__name__)

VECTOR_INDEX_NAME = "vector_index"


async def ensure_indexes(db: AsyncDatabase[Any], embedding_dimension: int = 768) -> None:
    await db["users"].create_index([("email", ASCENDING)], unique=True)

    await db["refresh_tokens"].create_index([("token_hash", ASCENDING)], unique=True)
    await db["refresh_tokens"].create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)
    await db["refresh_tokens"].create_index([("family_id", ASCENDING)])
    await db["refresh_tokens"].create_index([("user_id", ASCENDING)])

    await db["user_settings"].create_index([("user_id", ASCENDING)], unique=True)

    await db["projects"].create_index([("owner_id", ASCENDING), ("created_at", DESCENDING)])

    await db["pipelines"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("version", DESCENDING)],
        unique=True,
    )

    await db["documents"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("created_at", DESCENDING)]
    )

    await db["document_chunks"].create_index(
        [
            ("owner_id", ASCENDING),
            ("project_id", ASCENDING),
            ("document_id", ASCENDING),
            ("chunk_index", ASCENDING),
        ]
    )

    await db["traces"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("created_at", DESCENDING)]
    )
    await db["traces"].create_index(
        [("owner_id", ASCENDING), ("status", ASCENDING), ("created_at", DESCENDING)]
    )

    await db["datasets"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("created_at", DESCENDING)]
    )
    await db["experiments"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("created_at", DESCENDING)]
    )
    await db["evaluation_runs"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("created_at", DESCENDING)]
    )
    await db["security_reports"].create_index(
        [("owner_id", ASCENDING), ("project_id", ASCENDING), ("created_at", DESCENDING)]
    )
    await db["jobs"].create_index([("owner_id", ASCENDING), ("created_at", DESCENDING)])
    await db["ragas_cache"].create_index([("cache_key", ASCENDING)], unique=True)

    await ensure_vector_index(db, embedding_dimension=embedding_dimension)


async def ensure_vector_index(db: AsyncDatabase[Any], embedding_dimension: int = 768) -> bool:
    collection = db["document_chunks"]
    # Ensure collection exists before creating search index
    existing_collections = await db.list_collection_names()
    if "document_chunks" not in existing_collections:
        await db.create_collection("document_chunks")

    try:
        cursor = await collection.list_search_indexes(name=VECTOR_INDEX_NAME)
        existing = [idx async for idx in cursor]
        if existing:
            return True

        model = SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": embedding_dimension,
                        "similarity": "cosine",
                    },
                    {"type": "filter", "path": "owner_id"},
                    {"type": "filter", "path": "project_id"},
                ]
            },
            name=VECTOR_INDEX_NAME,
            type="vectorSearch",
        )
        await collection.create_search_index(model=model)
        logger.info("Created Atlas vector search index", extra={"index_name": VECTOR_INDEX_NAME})
        return True
    except Exception as exc:
        logger.warning(
            "Vector search index check/creation skipped or failed",
            extra={"reason": type(exc).__name__},
        )
        return False


async def check_vector_index_ready(db: AsyncDatabase[Any]) -> bool:
    try:
        collection = db["document_chunks"]
        cursor = await collection.list_search_indexes(name=VECTOR_INDEX_NAME)
        indexes = [idx async for idx in cursor]
        if not indexes:
            return False
        status = indexes[0].get("status", "")
        return status in {"READY", "ACTIVE", ""} or bool(indexes[0].get("queryable", False))
    except Exception:
        return False
