import pytest
from app.core.config import Settings
from app.main import create_app
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import ValidationError


def _valid_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "env": "test",
        "jwt_secret": "a" * 32,
        "fernet_key": Fernet.generate_key().decode("utf-8"),
        "cors_origins": ["http://localhost:3000"],
        "offline_mode": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_settings_rejects_short_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        _valid_settings(jwt_secret="too-short")


def test_settings_rejects_invalid_fernet_key() -> None:
    with pytest.raises(ValidationError):
        _valid_settings(fernet_key="not-a-valid-fernet-key")


def test_settings_rejects_wildcard_cors() -> None:
    with pytest.raises(ValidationError):
        _valid_settings(cors_origins=["*"])


def test_production_disables_docs() -> None:
    app = create_app(
        _valid_settings(
            env="production",
            mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/ragops",
            cookie_secure=True,
        )
    )
    assert app.docs_url is None
    assert app.redoc_url is None
    assert app.openapi_url is None
    client = TestClient(app, raise_server_exceptions=False)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_liveness_and_security_headers() -> None:
    app = create_app(_valid_settings())
    # TestClient without lifespan for pure route + middleware check
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert "X-Request-ID" in resp.headers
