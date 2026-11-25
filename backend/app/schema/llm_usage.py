"""Provider and model metadata shared by query and history responses."""

from typing import Literal

from pydantic import BaseModel, Field


class LLMAttempt(BaseModel):
    prompt: str
    provider: str
    model: str
    requested_model: str
    status: Literal["succeeded", "failed", "cancelled", "unknown"]
    error_type: str | None = None


class LLMUsage(BaseModel):
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_attempts: list[LLMAttempt] = Field(default_factory=list)
