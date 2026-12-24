from unittest.mock import patch

import pytest
from app.core.config import Settings
from app.core.rate_limit import get_client_ip
from app.guardrails.pii import process_pii
from app.rag.chunking import extract_text_from_bytes
from app.schemas.pipeline import PipelineConfig, resolve_pipeline_config
from cryptography.fernet import Fernet
from pydantic import ValidationError
from starlette.requests import Request


def test_production_config_rejects_missing_or_weak_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MONGODB_URI", raising=False)
    valid_fernet = Fernet.generate_key().decode("utf-8")
    valid_jwt = "prod-jwt-secret-key-at-least-32-bytes-long!!"

    # Weak JWT secret (< 32 bytes)
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            env="production",
            mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/ragops",
            jwt_secret="too-short",
            fernet_key=valid_fernet,
            cookie_secure=True,
        )

    # Invalid Fernet key
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            env="production",
            mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/ragops",
            jwt_secret=valid_jwt,
            fernet_key="not-a-valid-fernet-key",
            cookie_secure=True,
        )

    # Missing MONGODB_URI in production
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            env="production",
            jwt_secret=valid_jwt,
            fernet_key=valid_fernet,
            cookie_secure=True,
        )

    # Dev defaults rejected in production
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            env="production",
            mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/ragops",
            jwt_secret="dev-only-jwt-secret-key-must-be-at-least-32-bytes",
            fernet_key=valid_fernet,
            cookie_secure=True,
        )

    # COOKIE_SECURE=false rejected in production
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            env="production",
            mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/ragops",
            jwt_secret=valid_jwt,
            fernet_key=valid_fernet,
            cookie_secure=False,
        )

    # Valid production config succeeds
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="production",
        mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/ragops",
        jwt_secret=valid_jwt,
        fernet_key=valid_fernet,
        cookie_secure=True,
        cors_origins=["https://ragops.vercel.app"],
    )
    assert cfg.env == "production"


def _req_with_ip(peer_ip: str, xff: str | None = None) -> Request:
    headers: list[tuple[bytes, bytes]] = []
    if xff is not None:
        headers.append((b"x-forwarded-for", xff.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/health",
        "headers": headers,
        "client": (peer_ip, 12345),
    }
    return Request(scope)


def test_proxy_aware_client_ip() -> None:
    # Trusted proxy honors X-Forwarded-For (rightmost untrusted hop)
    req_trusted = _req_with_ip("10.0.0.5", "198.51.100.1, 203.0.113.42, 172.16.0.2")
    assert get_client_ip(req_trusted) == "203.0.113.42"

    # Untrusted peer cannot spoof X-Forwarded-For
    req_untrusted = _req_with_ip("198.51.100.99", "1.2.3.4")
    assert get_client_ip(req_untrusted) == "198.51.100.99"


def test_pii_always_uses_small_spacy_model() -> None:
    with patch("app.guardrails.pii._get_engines") as mock_engines:
        mock_engines.side_effect = RuntimeError("stop")
        with pytest.raises(RuntimeError, match="stop"):
            process_pii(
                "Alice visited Seattle",
                mode="mask",
                entities=["PERSON", "LOCATION"],
            )
        mock_engines.assert_called_once_with("en_core_web_sm")


def test_extract_text_from_bytes() -> None:
    pages = extract_text_from_bytes(b"# Hello\n\nWorld", "md")
    assert pages == [("# Hello\n\nWorld", {})]


def test_resolve_pipeline_config_uses_env_model() -> None:
    cfg_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="test",
        jwt_secret="prod-jwt-secret-key-at-least-32-bytes-long!!",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        groq_model="openai/gpt-oss-120b",
    )
    resolved = resolve_pipeline_config(PipelineConfig(), cfg_settings)
    assert resolved.model == "openai/gpt-oss-120b"
    custom = resolve_pipeline_config(PipelineConfig(model="llama-3.1-8b-instant"), cfg_settings)
    assert custom.model == "llama-3.1-8b-instant"
