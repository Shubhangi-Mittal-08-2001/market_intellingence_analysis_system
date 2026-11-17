"""Response schemas for listing and viewing persisted query history."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.schema.retrieval import (
    QueryType,
    RetrievalMethod,
    RetrievalPlan,
    SourceCitation,
)

QueryStatus = Literal["started", "completed", "failed"]


class QueryHistorySummary(BaseModel):
    """Concise query history row returned by the paginated list API."""

    model_config = ConfigDict(extra="forbid")

    query_id: UUID
    session_id: UUID
    query: str
    normalized_query: str | None
    query_type: QueryType | None
    answer: str | None
    evidence_sufficient: bool | None
    status: QueryStatus
    error_stage: str | None
    created_at: datetime
    completed_at: datetime | None


class QueryHistoryDetail(QueryHistorySummary):
    """Complete query record, including retrieval context and sources."""

    top_k: int
    retrieval_methods: list[RetrievalMethod]
    retrieval_plan: RetrievalPlan | None
    sources: list[SourceCitation]
