from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.db.client import get_client, get_db
from app.db.indexes import check_vector_index_ready

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
async def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def readiness() -> JSONResponse:
    mongo_ok = False
    vector_ok = False
    try:
        client = get_client()
        await client.admin.command("ping")
        mongo_ok = True
        db = get_db()
        vector_ok = await check_vector_index_ready(db)
    except Exception:
        mongo_ok = False

    ready = mongo_ok
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "ok" if ready else "not_ready",
            "mongo": mongo_ok,
            "vector_index": vector_ok,
        },
    )
