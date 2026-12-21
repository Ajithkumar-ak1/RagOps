from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.core.exceptions import ConflictError


class UserRepository:
    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.users = db["users"]
        self.refresh_tokens = db["refresh_tokens"]
        self.user_settings = db["user_settings"]

    async def create_user(self, name: str, email: str, password_hash: str) -> dict[str, Any]:
        now = datetime.now(UTC)
        doc: dict[str, Any] = {
            "name": name,
            "email": email.lower(),
            "password_hash": password_hash,
            "created_at": now,
            "updated_at": now,
        }
        try:
            res = await self.users.insert_one(doc)
        except DuplicateKeyError as exc:
            raise ConflictError("Unable to complete registration with the provided details") from exc
        doc["_id"] = res.inserted_id

        await self.user_settings.insert_one(
            {
                "user_id": str(res.inserted_id),
                "pii_masking": True,
                "output_guard": True,
                "simulate_groq_failure": False,
                "groq_api_key_enc": None,
                "groq_api_key_last4": None,
                "gemini_api_key_enc": None,
                "gemini_api_key_last4": None,
                "updated_at": now,
            }
        )
        return doc

    async def get_by_email(self, email: str) -> dict[str, Any] | None:
        return await self.users.find_one({"email": email.lower()})

    async def get_by_id(self, user_id: ObjectId) -> dict[str, Any] | None:
        return await self.users.find_one({"_id": user_id})

    async def update_profile(
        self, user_id: ObjectId, name: str | None, email: str | None
    ) -> dict[str, Any] | None:
        updates: dict[str, Any] = {"updated_at": datetime.now(UTC)}
        if name is not None:
            updates["name"] = name
        if email is not None:
            updates["email"] = email.lower()
        try:
            return await self.users.find_one_and_update(
                {"_id": user_id},
                {"$set": updates},
                return_document=True,
            )
        except DuplicateKeyError as exc:
            raise ConflictError("An account with this email already exists") from exc

    async def insert_refresh_token(
        self,
        *,
        user_id: str,
        token_hash: str,
        family_id: str,
        expires_at: datetime,
        user_agent: str,
        ip: str,
    ) -> None:
        await self.refresh_tokens.insert_one(
            {
                "user_id": user_id,
                "token_hash": token_hash,
                "family_id": family_id,
                "expires_at": expires_at,
                "revoked": False,
                "replaced_by": None,
                "created_at": datetime.now(UTC),
                "user_agent": user_agent[:256],
                "ip": ip[:64],
            }
        )

    async def get_refresh_token(self, token_hash: str) -> dict[str, Any] | None:
        return await self.refresh_tokens.find_one({"token_hash": token_hash})

    async def revoke_refresh_token(
        self, token_hash: str, replaced_by: str | None = None
    ) -> None:
        await self.refresh_tokens.update_one(
            {"token_hash": token_hash},
            {"$set": {"revoked": True, "replaced_by": replaced_by}},
        )

    async def revoke_family(self, family_id: str) -> None:
        await self.refresh_tokens.update_many(
            {"family_id": family_id},
            {"$set": {"revoked": True}},
        )

    async def get_user_settings(self, user_id: str) -> dict[str, Any] | None:
        return await self.user_settings.find_one({"user_id": user_id})

    async def upsert_user_settings(
        self, user_id: str, updates: dict[str, Any]
    ) -> dict[str, Any] | None:
        return await self.user_settings.find_one_and_update(
            {"user_id": user_id},
            {"$set": updates, "$setOnInsert": {"user_id": user_id}},
            upsert=True,
            return_document=True,
        )
