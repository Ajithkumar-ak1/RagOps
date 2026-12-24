from typing import Any

from bson import ObjectId
from gridfs import AsyncGridFSBucket
from gridfs.errors import NoFile
from pymongo.asynchronous.database import AsyncDatabase


def get_bucket(db: AsyncDatabase[Any]) -> AsyncGridFSBucket:
    return AsyncGridFSBucket(db, bucket_name="uploads")


async def upload_bytes(
    db: AsyncDatabase[Any],
    *,
    filename: str,
    data: bytes,
    metadata: dict[str, Any] | None = None,
) -> str:
    bucket = get_bucket(db)
    file_id = await bucket.upload_from_stream(
        filename,
        data,
        metadata=metadata,
    )
    return str(file_id)


async def download_bytes(db: AsyncDatabase[Any], file_id: str) -> bytes:
    bucket = get_bucket(db)
    oid = ObjectId(file_id)
    stream = await bucket.open_download_stream(oid)
    return bytes(await stream.read())


async def delete_file(db: AsyncDatabase[Any], file_id: str | None) -> None:
    if not file_id or not ObjectId.is_valid(file_id):
        return
    bucket = get_bucket(db)
    try:
        await bucket.delete(ObjectId(file_id))
    except NoFile:
        return
