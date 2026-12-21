from pydantic import BaseModel, Field

from app.schemas.common import StrictBaseModel


class UserSettingsResponse(BaseModel):
    pii_masking: bool = True
    output_guard: bool = True
    simulate_groq_failure: bool = False
    has_groq_key: bool = False
    groq_key_last4: str | None = None
    has_gemini_key: bool = False
    gemini_key_last4: str | None = None


class UpdateSettingsRequest(StrictBaseModel):
    pii_masking: bool | None = None
    output_guard: bool | None = None
    simulate_groq_failure: bool | None = None


class UpdateProviderKeysRequest(StrictBaseModel):
    groq_api_key: str | None = Field(default=None, max_length=256)
    gemini_api_key: str | None = Field(default=None, max_length=256)
