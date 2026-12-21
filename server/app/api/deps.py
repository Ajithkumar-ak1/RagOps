from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError
from app.core.security import decode_access_token, decrypt_secret, parse_object_id
from app.db.client import get_db
from app.rag.embeddings import EmbeddingProvider, build_embedding_provider
from app.repositories.project_repo import ProjectRepository
from app.repositories.trace_repo import TraceRepository
from app.repositories.user_repo import UserRepository

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class UserContext:
    id: str
    name: str
    email: str


def get_app_settings(request: Request) -> Settings:
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings or get_settings()


def get_database() -> AsyncDatabase[Any]:
    return get_db()


def get_project_repo(
    db: AsyncDatabase[Any] = Depends(get_database),
) -> ProjectRepository:
    return ProjectRepository(db)


def get_trace_repo(
    db: AsyncDatabase[Any] = Depends(get_database),
) -> TraceRepository:
    return TraceRepository(db)


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> UserContext:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Missing bearer token")

    payload = decode_access_token(credentials.credentials, settings)
    user_id = str(payload["sub"])
    request.state.user_id = user_id

    repo = UserRepository(db)
    user = await repo.get_by_id(parse_object_id(user_id, "user_id"))
    if user is None:
        raise UnauthorizedError("User no longer exists")

    return UserContext(
        id=str(user["_id"]),
        name=user["name"],
        email=user["email"],
    )


async def get_embedding_provider(
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> EmbeddingProvider:
    user_settings = await UserRepository(db).get_user_settings(current_user.id)
    user_gemini_key: str | None = None
    if user_settings and user_settings.get("gemini_api_key_enc"):
        try:
            user_gemini_key = decrypt_secret(
                user_settings["gemini_api_key_enc"], settings.fernet_key
            )
        except ValueError:
            user_gemini_key = None
    return build_embedding_provider(settings, user_gemini_key=user_gemini_key)
