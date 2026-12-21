from datetime import UTC, datetime, timedelta

import jwt
import pytest
from app.core.config import Settings
from app.core.csrf import CSRF_COOKIE_NAME, CSRF_HEADER_NAME, verify_csrf
from app.core.exceptions import BadRequestError, ForbiddenError, UnauthorizedError
from app.core.logging import redact_value
from app.core.security import (
    create_access_token,
    decode_access_token,
    decrypt_secret,
    encrypt_secret,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    mask_secret_last4,
    parse_object_id,
    verify_password,
)
from cryptography.fernet import Fernet
from starlette.requests import Request


def _settings() -> Settings:
    return Settings(
        env="test",
        jwt_secret="super-secret-jwt-key-at-least-32-bytes",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=True,
    )


def test_password_hash_and_verify() -> None:
    hashed = hash_password("correct-horse-battery-staple")
    assert hashed.startswith("$argon2id$")
    assert verify_password("correct-horse-battery-staple", hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_jwt_create_decode_and_tamper() -> None:
    cfg = _settings()
    token = create_access_token("507f1f77bcf86cd799439011", cfg)
    payload = decode_access_token(token, cfg)
    assert payload["sub"] == "507f1f77bcf86cd799439011"
    assert payload["type"] == "access"
    assert "jti" in payload

    # Tampered signature
    tampered = token[:-4] + "aaaa"
    with pytest.raises(UnauthorizedError):
        decode_access_token(tampered, cfg)

    # Expired token
    expired_payload = {
        "sub": "507f1f77bcf86cd799439011",
        "iat": int((datetime.now(UTC) - timedelta(hours=2)).timestamp()),
        "exp": int((datetime.now(UTC) - timedelta(hours=1)).timestamp()),
        "jti": "abc",
        "type": "access",
    }
    expired_token = jwt.encode(expired_payload, cfg.jwt_secret, algorithm="HS256")
    with pytest.raises(UnauthorizedError):
        decode_access_token(expired_token, cfg)


def test_refresh_token_hashing() -> None:
    raw = generate_refresh_token()
    assert len(raw) >= 32
    h1 = hash_refresh_token(raw)
    h2 = hash_refresh_token(raw)
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != raw


def _make_request(cookies: dict[str, str], headers: dict[str, str]) -> Request:
    cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items())
    raw_headers: list[tuple[bytes, bytes]] = []
    if cookie_header:
        raw_headers.append((b"cookie", cookie_header.encode("latin-1")))
    for k, v in headers.items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/refresh",
        "headers": raw_headers,
    }
    return Request(scope)


def test_csrf_double_submit() -> None:
    # Missing both
    with pytest.raises(ForbiddenError):
        verify_csrf(_make_request({}, {}))

    # Mismatch
    with pytest.raises(ForbiddenError):
        verify_csrf(
            _make_request(
                {CSRF_COOKIE_NAME: "abc"},
                {CSRF_HEADER_NAME: "xyz"},
            )
        )

    # Match
    verify_csrf(
        _make_request(
            {CSRF_COOKIE_NAME: "token-123"},
            {CSRF_HEADER_NAME: "token-123"},
        )
    )


def test_fernet_encryption_and_mask() -> None:
    cfg = _settings()
    secret = "gsk_test_1234567890abcdef"
    enc = encrypt_secret(secret, cfg.fernet_key)
    assert enc != secret
    assert decrypt_secret(enc, cfg.fernet_key) == secret
    assert mask_secret_last4(secret) == "cdef"


def test_parse_object_id() -> None:
    oid = parse_object_id("507f1f77bcf86cd799439011")
    assert str(oid) == "507f1f77bcf86cd799439011"
    with pytest.raises(BadRequestError):
        parse_object_id("not-an-object-id")


def test_log_redaction() -> None:
    assert redact_value("password", "secret123") == "[REDACTED]"
    assert redact_value("groq_api_key", "gsk_123456") == "[REDACTED]"
    assert "[REDACTED]" in redact_value("msg", "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def")
