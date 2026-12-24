from functools import lru_cache
from pathlib import Path
from typing import Literal

from cryptography.fernet import Fernet
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_SERVER_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_DEV_JWT_SECRET = "dev-only-jwt-secret-key-must-be-at-least-32-bytes"
_DEV_FERNET_KEY = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_SERVER_ENV_PATH), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    env: Literal["development", "production", "test"] = "development"
    app_name: str = "RAGOps"
    log_level: str = "INFO"

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017/?directConnection=true"
    mongodb_db_name: str = "ragops"

    # Auth & Security
    jwt_secret: str = Field(..., min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_access_expire_minutes: int = Field(default=15, ge=1, le=60)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=30)
    cookie_secure: bool = False
    fernet_key: str

    # CORS & Proxy
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    trusted_proxies: list[str] = Field(
        default_factory=lambda: ["127.0.0.1", "::1", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
    )

    # Uploads
    upload_dir: str = "./data/uploads"
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_docs_per_project: int = Field(default=50, ge=1, le=500)

    # Providers
    offline_mode: bool = False
    gemini_api_key: str = ""
    groq_api_key: str = ""
    embedding_model: str = "gemini-embedding-2"
    embedding_dimension: int = 768
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_model: str = "gemini-2.5-flash"

    # Evaluation & LLM Rate Limits
    baseline_faithfulness_threshold: float = -0.02
    eval_question_timeout_seconds: float = Field(default=90.0, ge=0.01)
    eval_llm_timeout_seconds: float = Field(default=20.0, ge=0.01)
    eval_max_concurrency: int = Field(default=2, ge=1, le=16)
    eval_judge_provider: Literal["groq", "gemini"] = "groq"
    eval_judge_model: str = "llama-3.1-8b-instant"
    eval_stale_heartbeat_seconds: int = Field(default=120, ge=10)
    groq_rpm: int = Field(default=30, ge=1)
    groq_tpm: int = Field(default=6000, ge=100)
    gemini_rpm: int = Field(default=15, ge=1)
    gemini_tpm: int = Field(default=32000, ge=100)

    # Rate limits (can be overridden in tests)
    rate_limit_enabled: bool = True

    @field_validator("jwt_secret")
    @classmethod
    def validate_jwt_secret(cls, v: str) -> str:
        if len(v.encode("utf-8")) < 32:
            raise ValueError("JWT_SECRET must be at least 32 bytes")
        return v

    @field_validator("fernet_key")
    @classmethod
    def validate_fernet_key(cls, v: str) -> str:
        try:
            Fernet(v.encode("utf-8"))
        except Exception as exc:
            raise ValueError("FERNET_KEY must be a valid URL-safe base64-encoded 32-byte key") from exc
        return v

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, v: list[str]) -> list[str]:
        if "*" in v:
            raise ValueError("CORS_ORIGINS must not contain '*'")
        return v

    @model_validator(mode="after")
    def validate_production_settings(self) -> "Settings":
        if self.env == "production":
            if "mongodb_uri" not in self.model_fields_set or not self.mongodb_uri.strip():
                raise ValueError("MONGODB_URI must be explicitly set in production")
            if self.jwt_secret == _DEV_JWT_SECRET:
                raise ValueError("JWT_SECRET must not use the dev default in production")
            if self.fernet_key == _DEV_FERNET_KEY:
                raise ValueError("FERNET_KEY must not use the dev default in production")
            if not self.cookie_secure:
                raise ValueError("COOKIE_SECURE must be true in production")
            if not self.cors_origins:
                raise ValueError("CORS_ORIGINS must not be empty in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
