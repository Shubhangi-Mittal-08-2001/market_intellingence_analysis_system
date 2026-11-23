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

AgentName = Literal["competitor_intelligence", "market_trends"]
ExecutionStatus = Literal["completed", "partial"]
RoutingPattern = Literal["hierarchical", "sequential", "parallel", "controlled"]


class SpecialistTask(BaseModel):
    """A bounded assignment from the central orchestrator."""
    # model_config = ConfigDict(extra="forbid") 
    # means that any extra fields not defined in the model will raise a validation error.
    #  This ensures that only the specified fields are allowed in the SpecialistTask model,
    #  providing strict validation and preventing unexpected data from being included.
    model_config = ConfigDict(extra="forbid")

    agent: AgentName
    objective: str = Field(min_length=1)


class SpecialistQuality(BaseModel):
    """Agent self-assessment that is independently checked by the graph."""

    model_config = ConfigDict(extra="forbid")

    relevance: bool
    completeness: bool
    evidence_sufficiency: bool
    source_traceability: bool
    output_quality: bool
    evidence_gaps: list[str] = Field(default_factory=list)


class SpecialistDraft(BaseModel):
    """Structured, source-addressable output from a specialist."""

    model_config = ConfigDict(extra="forbid")

    finding: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    quality: SpecialistQuality
    external_research_needed: bool = False
    external_research_query: str | None = None
    external_entities: list[str] = Field(default_factory=list)
    industry_research_query: str | None = None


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
    working_evidence: list[RetrievedEvidence]
    attempt_draft: dict[str, Any] | None
    best_draft: dict[str, Any] | None
    best_quality_score: int
    best_evidence_references: list[str]
    best_cited_evidence_keys: list[str]
    quality_result: dict[str, Any]
    retrieval_retry_reason: str | None
    retrieval_attempted: bool
    external_research_attempted: bool
    external_research_needed: bool
    external_research_query: str | None
    external_entities: list[str]
    industry_research_query: str | None
    external_research_status: str
    refinement_count: int
    status: str
    action_error: str | None
    selected_tools: Annotated[list[str], operator.add]
    actions: Annotated[list[str], operator.add]
    status_history: Annotated[list[str], operator.add]
    quality_results: Annotated[list[dict[str, Any]], operator.add]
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
    controlled_capabilities: list[str]
    external_research_requested: bool
    routing_pattern: RoutingPattern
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
    routing_pattern: str
    delegation_reason: str
    controlled_capabilities: list[str]
    specialist_tasks: list[dict[str, Any]]
    agent_findings: list[dict[str, Any]]
    specialist_evidence: list[dict[str, Any]]
