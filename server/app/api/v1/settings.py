from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext, get_app_settings, get_current_user, get_database
from app.core.config import Settings
from app.core.security import encrypt_secret, mask_secret_last4
from app.repositories.user_repo import UserRepository
from app.schemas.settings import (
    UpdateProviderKeysRequest,
    UpdateSettingsRequest,
    UserSettingsResponse,
)

router = APIRouter(prefix="/settings", tags=["settings"])


def _to_response(doc: dict[str, Any] | None) -> UserSettingsResponse:
    if doc is None:
        return UserSettingsResponse()
    return UserSettingsResponse(
        pii_masking=bool(doc.get("pii_masking", True)),
        output_guard=bool(doc.get("output_guard", True)),
        simulate_groq_failure=bool(doc.get("simulate_groq_failure", False)),
        has_groq_key=bool(doc.get("groq_api_key_enc")),
        groq_key_last4=doc.get("groq_api_key_last4"),
        has_gemini_key=bool(doc.get("gemini_api_key_enc")),
        gemini_key_last4=doc.get("gemini_api_key_last4"),
    )


@router.get("", response_model=UserSettingsResponse)
async def get_user_settings(
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
) -> UserSettingsResponse:
    doc = await UserRepository(db).get_user_settings(current_user.id)
    return _to_response(doc)


@router.patch("", response_model=UserSettingsResponse)
async def update_user_settings(
    body: UpdateSettingsRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
) -> UserSettingsResponse:
    updates: dict[str, Any] = {"updated_at": datetime.now(UTC)}
    if body.pii_masking is not None:
        updates["pii_masking"] = body.pii_masking
    if body.output_guard is not None:
        updates["output_guard"] = body.output_guard
    if body.simulate_groq_failure is not None:
        updates["simulate_groq_failure"] = body.simulate_groq_failure

    doc = await UserRepository(db).upsert_user_settings(current_user.id, updates)
    return _to_response(doc)


@router.put("/provider-keys", response_model=UserSettingsResponse)
async def update_provider_keys(
    body: UpdateProviderKeysRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> UserSettingsResponse:
    updates: dict[str, Any] = {"updated_at": datetime.now(UTC)}
    if body.groq_api_key is not None:
        key = body.groq_api_key.strip()
        if key:
            updates["groq_api_key_enc"] = encrypt_secret(key, settings.fernet_key)
            updates["groq_api_key_last4"] = mask_secret_last4(key)
        else:
            updates["groq_api_key_enc"] = None
            updates["groq_api_key_last4"] = None

    if body.gemini_api_key is not None:
        key = body.gemini_api_key.strip()
        if key:
            updates["gemini_api_key_enc"] = encrypt_secret(key, settings.fernet_key)
            updates["gemini_api_key_last4"] = mask_secret_last4(key)
        else:
            updates["gemini_api_key_enc"] = None
            updates["gemini_api_key_last4"] = None

    doc = await UserRepository(db).upsert_user_settings(current_user.id, updates)
    return _to_response(doc)
