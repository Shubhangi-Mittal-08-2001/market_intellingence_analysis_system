"""Typed state and result schemas for LangGraph agent orchestration."""

from dataclasses import dataclass
import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.schema.retrieval import (
    GeneratedAnswer,
    RetrievalMethod,
    RetrievalPlan,
    RetrievedEvidence,
)

AgentName = Literal[
    "competitor_intelligence",
    "market_trends",
    "pricing_analysis",
]
ExecutionStatus = Literal["completed", "partial"]


class SpecialistTask(BaseModel):
    """A bounded assignment from the central orchestrator."""
    model_config = ConfigDict(extra="forbid")

    agent: AgentName
    objective: str = Field(min_length=1)


class SpecialistDraft(BaseModel):
    """Structured, source-addressable output from a specialist."""

    model_config = ConfigDict(extra="forbid")

    finding: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class SpecialistPlan(BaseModel):
    """Context sufficiency and retrieval choices for one specialist attempt."""

    model_config = ConfigDict(extra="forbid")

    context_sufficient: bool
    missing_evidence: list[str] = Field(default_factory=list)
    retrieval_methods: list[RetrievalMethod] = Field(default_factory=list)
    external_search_needed: bool = False
    external_search_query: str | None = None


class SpecialistCheck(BaseModel):
    """Prompt judged checks for a specialist draft."""

    model_config = ConfigDict(extra="forbid")

    answer_complete: bool
    answer_relevant: bool
    answer_faithful: bool
    refinement_reasons: list[str] = Field(default_factory=list)


class SpecialistState(TypedDict, total=False):
    task: dict[str, Any]
    query: str
    focus: str
    user_id: str
    top_k: int
    document_ids: list[str]
    request_deadline: float | None
    shared_evidence: list[RetrievedEvidence]
    initial_retrieval_methods: list[RetrievalMethod]
    prior_findings: list[dict[str, Any]]
    target_query: str
    planned_retrieval_methods: list[RetrievalMethod]
    planning_gaps: list[str]
    planned_external_search: bool
    external_search_query: str | None
    working_evidence: list[RetrievedEvidence]
    attempt_draft: dict[str, Any] | None
    best_draft: dict[str, Any] | None
    best_attempt_score: int
    best_evidence_references: list[str]
    best_cited_evidence_keys: list[str]
    check_result: dict[str, Any]
    retrieval_retry_reason: str | None
    retrieval_attempted: bool
    external_research_status: str
    refinement_count: int
    status: str
    action_error: str | None
    planned_tools: Annotated[list[str], operator.add]
    actions: Annotated[list[str], operator.add]
    status_history: Annotated[list[str], operator.add]
    check_history: Annotated[list[dict[str, Any]], operator.add]
    final_finding: dict[str, Any]


class OrchestratorState(TypedDict, total=False):
    query_id: str | None
    query: str
    user_id: str
    top_k: int
    document_ids: list[str]
    request_deadline: float | None
    plan: RetrievalPlan
    evidence: list[RetrievedEvidence]
    specialist_tasks: list[dict[str, Any]]
    external_research_requested: bool
    external_research_query: str | None
    external_research_status: str
    supervisor_selected_tools: list[str]
    delegation_reason: str
    agent_findings: Annotated[list[dict[str, Any]], operator.add]
    specialist_evidence: Annotated[list[dict[str, Any]], operator.add]
    generated_answer: GeneratedAnswer


@dataclass
class OrchestrationResult:
    """RAG output plus internal delegation diagnostics for tracing."""

    plan: RetrievalPlan
    evidence: list[RetrievedEvidence]
    generated_answer: GeneratedAnswer
    delegation_reason: str
    specialist_tasks: list[dict[str, Any]]
    supervisor_selected_tools: list[str]
    agent_findings: list[dict[str, Any]]
    specialist_evidence: list[dict[str, Any]]
