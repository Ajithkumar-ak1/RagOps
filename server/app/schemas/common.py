from pydantic import BaseModel, ConfigDict


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PaginatedResponse[T](BaseModel):
    items: list[T]
    next_cursor: str | None = None
    total: int = 0
