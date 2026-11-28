"""Generation controls shared by the raw and chat APIs."""

from copy import copy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model


class GenerationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    max_tokens: int = Field(default=8192, ge=1)
    unchecked: int = Field(default=511, ge=0)
    seed_tokens: int = Field(default=1, ge=1)
    check_tokens: int | None = Field(default=None, ge=0)
    repair_passes: int = Field(default=0, ge=0, le=8)
    repair_gap: float = Field(default=2.0, ge=0, allow_inf_nan=False)
    sampler: Literal["native", "adaptive", "auto", "in_request", "fitted"] = "native"
    copy_max_tokens: int = Field(default=512, ge=48, le=1024)
    copy_policy: Literal["last", "suffix", "cost"] = "last"


def with_defaults(request_type, overrides):
    """Set omission defaults in both FastAPI validation and the published schema."""
    if not overrides:
        return request_type
    fields = {}
    for name, value in overrides.items():
        field = copy(request_type.model_fields[name])
        field.default = value
        fields[name] = (field.annotation, field)
    return create_model(request_type.__name__, __base__=request_type, **fields)
