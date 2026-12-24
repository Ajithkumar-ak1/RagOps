from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings

_client: AsyncMongoClient | None = None  # type: ignore[type-arg]
_db: AsyncDatabase | None = None  # type: ignore[type-arg]


async def connect_db(settings: Settings) -> AsyncDatabase:  # type: ignore[type-arg]
    global _client, _db
    _client = AsyncMongoClient(
        settings.mongodb_uri,
        tz_aware=True,
        maxPoolSize=20,
        minPoolSize=1,
        connectTimeoutMS=10000,
        socketTimeoutMS=20000,
        serverSelectionTimeoutMS=10000,
        retryWrites=True,
    )
    _db = _client[settings.mongodb_db_name]
    await _client.admin.command("ping")
    return _db


async def close_db() -> None:
    global _client, _db
    if _client is not None:
        await _client.close()
        _client = None
        _db = None


def get_db() -> AsyncDatabase:  # type: ignore[type-arg]
    if _db is None:
        raise RuntimeError("Database is not initialized")
    return _db


def get_client() -> AsyncMongoClient:  # type: ignore[type-arg]
    if _client is None:
        raise RuntimeError("Database client is not initialized")
    return _client
