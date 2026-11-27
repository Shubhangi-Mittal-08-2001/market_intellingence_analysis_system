"""Response schema for creating a query conversation session."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class QuerySessionResponse(BaseModel):
    """Identifier and creation timestamp for a user's new chat session."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    created_at: datetime


class QuerySessionSummary(BaseModel):
    """Persisted session row exposed by the user-scoped session list API."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    user_id: str
    created_at: datetime
    last_activity_at: datetime
    question_preview: str | None = None
