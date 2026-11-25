"""Typed state and results for ReAct-selected specialist agent workflows."""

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
SpecialistRetrievalMethod = Literal["semantic", "bm25", "sql"]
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
    retrieval_methods: list[SpecialistRetrievalMethod] = Field(
        default_factory=list
    )
    external_search_needed: bool = False
    external_search_query: str | None = None


class SpecialistCheck(BaseModel):
    """Prompt judged checks for query coverage and evidence faithfulness."""

    model_config = ConfigDict(extra="forbid")

    answer_complete: float = Field(strict=True, ge=0, le=1)
    answer_relevant: float = Field(strict=True, ge=0, le=1)
    answer_faithful: float = Field(strict=True, ge=0, le=1)
    refinement_reasons: list[str] = Field(default_factory=list)


class SpecialistRefinement(TypedDict):
    """The checked draft and feedback that the next attempt must address."""

    previous_draft: dict[str, Any] | None
    failed_checks: list[str]
    gaps: list[str]
    retrieval_reason: str | None
    planned_retrieval_methods: list[RetrievalMethod]
    external_search_query: str | None
    external_research_status: str


class SpecialistState(TypedDict, total=False):
    task: dict[str, Any]
    query: str
    session_summary: str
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
    planned_steps: list[str]
    context_inputs: list[str]
    planning_gaps: list[str]
    planned_external_search: bool
    external_search_query: str | None
    working_evidence: list[RetrievedEvidence]
    attempt_context: str
    attempt_draft: dict[str, Any] | None
    refinement: SpecialistRefinement
    best_draft: dict[str, Any] | None
    best_check_result: dict[str, Any] | None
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



@dataclass
class QueryProcessingResult:
    """RAG output plus selected-tool diagnostics for tracing and persistence."""

    plan: RetrievalPlan
    evidence: list[RetrievedEvidence]
    generated_answer: GeneratedAnswer
    delegation_reason: str
    specialist_tasks: list[dict[str, Any]]
    supervisor_selected_tools: list[str]
    agent_findings: list[dict[str, Any]]
    specialist_evidence: list[dict[str, Any]]


def agent_finding_trace_summary(finding: dict[str, Any]) -> dict[str, Any]:
    """Keep incomplete agent traces focused on checks and actionable gaps."""
    if finding.get("quality_status") == "passed":
        return finding
    return {
        "agent": finding.get("agent"),
        "status": finding.get("status"),
        "quality_status": finding.get("quality_status"),
        "answer_checks": finding.get("answer_checks", {}),
        "evidence_gaps": finding.get("evidence_gaps", []),
    }
