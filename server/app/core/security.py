import contextlib
import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from bson import ObjectId
from cryptography.fernet import Fernet, InvalidToken

from app.core.config import Settings
from app.core.exceptions import BadRequestError, UnauthorizedError

_ph = PasswordHasher(type=Type.ID)
# Pre-computed Argon2id hash used for constant-time-safe login when email does not exist
_DUMMY_HASH = _ph.hash("dummy-password-for-timing-equalization-only")


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _ph.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def dummy_verify_password(password: str) -> None:
    with contextlib.suppress(VerifyMismatchError, InvalidHashError):
        _ph.verify(_DUMMY_HASH, password)


def create_access_token(user_id: str, settings: Settings) -> str:
    now = datetime.now(UTC)
    exp = now + timedelta(minutes=settings.jwt_access_expire_minutes)
    payload: dict[str, Any] = {
        "sub": user_id,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": uuid.uuid4().hex,
        "type": "access",
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "iat", "exp", "jti", "type"]},
        )
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("Invalid or expired access token") from exc

    if payload.get("type") != "access" or not payload.get("sub"):
        raise UnauthorizedError("Invalid access token")
    return dict(payload)


def generate_refresh_token() -> str:
    return secrets.token_urlsafe(32)


def hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def encrypt_secret(plaintext: str, fernet_key: str) -> str:
    f = Fernet(fernet_key.encode("utf-8"))
    return f.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: str, fernet_key: str) -> str:
    f = Fernet(fernet_key.encode("utf-8"))
    try:
        return f.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Failed to decrypt stored secret") from exc


def decrypt_user_provider_keys(
    user_settings: dict[str, Any] | None, fernet_key: str
) -> tuple[str | None, str | None]:
    """Decrypt optional Groq and Gemini API keys from a user settings document."""
    if not user_settings:
        return None, None
    groq_key: str | None = None
    gemini_key: str | None = None
    if user_settings.get("groq_api_key_enc"):
        try:
            groq_key = decrypt_secret(user_settings["groq_api_key_enc"], fernet_key)
        except ValueError:
            groq_key = None
    if user_settings.get("gemini_api_key_enc"):
        try:
            gemini_key = decrypt_secret(user_settings["gemini_api_key_enc"], fernet_key)
        except ValueError:
            gemini_key = None
    return groq_key, gemini_key


def mask_secret_last4(plaintext: str) -> str:
    if len(plaintext) <= 4:
        return "****"
    return plaintext[-4:]


def parse_object_id(value: str, label: str = "id") -> ObjectId:
    if not ObjectId.is_valid(value):
        raise BadRequestError(f"Invalid {label} format", code="invalid_id")
    return ObjectId(value)
