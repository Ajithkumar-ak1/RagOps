import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from app.core.config import Settings
from app.core.exceptions import NotFoundError, UnauthorizedError
from app.core.security import (
    create_access_token,
    dummy_verify_password,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    parse_object_id,
    verify_password,
)
from app.repositories.user_repo import UserRepository
from app.schemas.auth import TokenResponse, UserResponse


def _to_user_response(doc: dict[str, Any]) -> UserResponse:
    return UserResponse(
        id=str(doc["_id"]),
        name=doc["name"],
        email=doc["email"],
        created_at=doc["created_at"],
    )


class AuthService:
    def __init__(self, repo: UserRepository, settings: Settings) -> None:
        self.repo = repo
        self.settings = settings

    async def register(
        self,
        *,
        name: str,
        email: str,
        password: str,
        user_agent: str,
        ip: str,
    ) -> tuple[TokenResponse, str]:
        pw_hash = hash_password(password)
        user = await self.repo.create_user(name=name, email=email, password_hash=pw_hash)
        return await self._issue_session(user, family_id=uuid.uuid4().hex, user_agent=user_agent, ip=ip)

    async def login(
        self,
        *,
        email: str,
        password: str,
        user_agent: str,
        ip: str,
    ) -> tuple[TokenResponse, str]:
        user = await self.repo.get_by_email(email)
        if user is None:
            dummy_verify_password(password)
            raise UnauthorizedError("Invalid email or password")

        if not verify_password(password, user["password_hash"]):
            raise UnauthorizedError("Invalid email or password")

        return await self._issue_session(user, family_id=uuid.uuid4().hex, user_agent=user_agent, ip=ip)

    async def refresh(
        self,
        *,
        raw_refresh_token: str | None,
        user_agent: str,
        ip: str,
    ) -> tuple[TokenResponse, str]:
        if not raw_refresh_token:
            raise UnauthorizedError("Missing refresh token")

        token_hash = hash_refresh_token(raw_refresh_token)
        record = await self.repo.get_refresh_token(token_hash)
        if record is None:
            raise UnauthorizedError("Invalid refresh token")

        if record.get("revoked"):
            # Reuse detection: revoke entire token family
            await self.repo.revoke_family(record["family_id"])
            raise UnauthorizedError("Refresh token reuse detected; session revoked")

        expires_at = record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= datetime.now(UTC):
            raise UnauthorizedError("Refresh token expired")

        user_oid = parse_object_id(record["user_id"], "user_id")
        user = await self.repo.get_by_id(user_oid)
        if user is None:
            await self.repo.revoke_family(record["family_id"])
            raise UnauthorizedError("User not found")

        new_raw_refresh = generate_refresh_token()
        new_hash = hash_refresh_token(new_raw_refresh)
        await self.repo.revoke_refresh_token(token_hash, replaced_by=new_hash)

        new_expires = datetime.now(UTC) + timedelta(days=self.settings.refresh_token_expire_days)
        await self.repo.insert_refresh_token(
            user_id=str(user["_id"]),
            token_hash=new_hash,
            family_id=record["family_id"],
            expires_at=new_expires,
            user_agent=user_agent,
            ip=ip,
        )

        access_token = create_access_token(str(user["_id"]), self.settings)
        return TokenResponse(access_token=access_token, user=_to_user_response(user)), new_raw_refresh

    async def logout(self, raw_refresh_token: str | None) -> None:
        if raw_refresh_token:
            token_hash = hash_refresh_token(raw_refresh_token)
            await self.repo.revoke_refresh_token(token_hash)

    async def get_me(self, user_id: str) -> UserResponse:
        user = await self.repo.get_by_id(parse_object_id(user_id, "user_id"))
        if user is None:
            raise NotFoundError("User not found")
        return _to_user_response(user)

    async def update_me(
        self, user_id: str, *, name: str | None, email: str | None
    ) -> UserResponse:
        user = await self.repo.update_profile(
            parse_object_id(user_id, "user_id"), name=name, email=email
        )
        if user is None:
            raise NotFoundError("User not found")
        return _to_user_response(user)

    async def _issue_session(
        self,
        user: dict[str, Any],
        *,
        family_id: str,
        user_agent: str,
        ip: str,
    ) -> tuple[TokenResponse, str]:
        user_id = str(user["_id"])
        raw_refresh = generate_refresh_token()
        token_hash = hash_refresh_token(raw_refresh)
        expires_at = datetime.now(UTC) + timedelta(days=self.settings.refresh_token_expire_days)
        await self.repo.insert_refresh_token(
            user_id=user_id,
            token_hash=token_hash,
            family_id=family_id,
            expires_at=expires_at,
            user_agent=user_agent,
            ip=ip,
        )
        access_token = create_access_token(user_id, self.settings)
        return TokenResponse(access_token=access_token, user=_to_user_response(user)), raw_refresh
