"""Response schemas for listing and viewing persisted query history."""

from datetime import datetime
from typing import Any, Literal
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
    document_ids: list[UUID]
    document_selection: dict[str, Any] | None = None
    normalized_query: str | None
    query_type: QueryType | None
    llm_provider: str | None
    llm_model: str | None
    human_handoff: dict[str, Any] | None
    answer: str | None
    response_kind: str = "answer"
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
