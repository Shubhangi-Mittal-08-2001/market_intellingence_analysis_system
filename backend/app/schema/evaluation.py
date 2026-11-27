"""Schemas for post-generation answer evaluation and escalation results."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, Field

from app.schema.llm_usage import LLMUsage

ANSWER_EVALUATOR_VERSION = "llm_judge_semantic_v6"

MetricStatus = Literal["scored", "not_applicable", "partial", "unavailable"]


class ClaimSupportJudgment(BaseModel):
    """Judge's support decision for one factual answer claim."""

    claim: str = Field(validation_alias=AliasChoices("claim", "text"))
    evidence_ids: list[str] = Field(default_factory=list)
    answer_citation_ids: list[str] = Field(default_factory=list)
    supported: bool
    reason: str


class ChunkRelevanceJudgment(BaseModel):
    """Judge's relevance decision for one retrieved evidence chunk."""

    evidence_id: str
    relevant: bool
    reason: str = "The evaluator did not provide a rationale."


class AnswerEvaluation(BaseModel):
    """Post-generation evaluator scores used for handoff and monitoring."""

    faithfulness: float | None = Field(default=None, ge=0, le=1)
    faithfulness_status: MetricStatus = "unavailable"
    faithfulness_rationale: str | None = None
    claim_judgments: list[ClaimSupportJudgment] = Field(default_factory=list)
    relevance: float | None = Field(default=None, ge=0, le=1)
    relevance_status: MetricStatus = "unavailable"
    relevance_rationale: str | None = None
    context_precision: float | None = Field(default=None, ge=0, le=1)
    context_precision_status: MetricStatus = "unavailable"
    context_precision_rationale: str | None = None
    chunk_judgments: list[ChunkRelevanceJudgment] = Field(default_factory=list)
    context_precision_passed: bool | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    confidence_status: MetricStatus = "unavailable"
    confidence_rationale: str | None = None
    confidence_calibration_status: Literal["uncalibrated", "calibrated"] = "uncalibrated"
    rationale: str | None = None
    evaluator_version: str = ANSWER_EVALUATOR_VERSION
    handoff_triggered: bool = False
    handoff_reason: str | None = None
    handoff_notification_status: Literal["sent", "failed"] | None = None
    langfuse_trace_id: str | None = None


class HumanEvaluationReview(BaseModel):
    """Reviewer labels used to measure evaluator agreement and calibration."""

    faithfulness: float | None = Field(default=None, ge=0, le=1)
    relevance: float = Field(ge=0, le=1)
    context_precision: float | None = Field(default=None, ge=0, le=1)
    evaluator_correct: bool
    comments: str | None = Field(default=None, max_length=4000)


class MetricCalibrationResult(BaseModel):
    """Agreement of an automated score with human score labels."""

    sample_count: int = Field(ge=0)
    mean_absolute_error: float | None = Field(default=None, ge=0, le=1)


class EvaluationCalibrationReport(BaseModel):
    """Summary of evaluator agreement for reviewed production queries."""

    reviewed_query_count: int = Field(ge=0)
    evaluator_version: str
    faithfulness: MetricCalibrationResult
    relevance: MetricCalibrationResult
    context_precision: MetricCalibrationResult
    confidence_sample_count: int = Field(ge=0)
    confidence_brier_score: float | None = Field(default=None, ge=0, le=1)
    confidence_expected_calibration_error: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


class HumanEvaluationReviewResponse(BaseModel):
    """Confirmation returned after saving a review label set."""

    query_id: UUID
    saved: bool
    review: HumanEvaluationReview


class EvaluationReviewContext(LLMUsage):
    """Full query, draft, and evidence bundle available to human reviewers."""

    query_id: UUID
    query: str
    generated_answer: str
    retrieved_evidence: list[dict[str, Any]]
    citations: list[dict[str, Any]] = Field(default_factory=list)
    evaluation: AnswerEvaluation


class PendingEvaluationReview(BaseModel):
    """A triggered handoff awaiting an administrator's review."""

    query_id: UUID
    session_id: UUID
    user_id: str
    query: str
    created_at: datetime
    handoff_reason: str | None = None
    handoff_priority: str | None = None
    notification_status: Literal["sent", "failed"] | None = None
