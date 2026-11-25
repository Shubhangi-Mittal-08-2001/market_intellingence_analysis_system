"""Request and response schemas for retrieval-augmented queries."""

from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from app.config.settings import default_top_k, india_standard_timezone
from app.schema.evaluation import AnswerEvaluation
from app.schema.llm_usage import LLMUsage

RetrievalMethod = Literal["semantic", "bm25", "sql", "mcp"]
QueryType = Literal["semantic", "keyword", "structured", "hybrid"]
DocumentStatus = Literal["processing", "processed", "failed"]
EvidenceStatus = Literal["sufficient", "insufficient"]
AnswerStatus = Literal[
    "ready",
    "clarification",
    "out_of_scope",
    "temporarily_unavailable",
    "no_evidence",
    "pending_human_review",
    "handoff_notification_failed",
]


@dataclass
class RetrievedEvidence:
    """One retrieved text passage or structured metadata result."""

    text: str
    source: str
    metadata: dict[str, Any]
    document_id: str | None = None
    node_id: str | None = None
    source_references: list[str] = field(default_factory=list)
    retrieval_methods: list[RetrievalMethod] = field(default_factory=list)
    rrf_score: float = 0.0
    # Set by the SQL retriever from the bound scope of a document count.
    document_scope_ids: tuple[str, ...] | None = None
    # Set by the SQL retriever for evidence from the shared market tables.
    is_shared_market_data: bool = False
    evidence_id: str = field(init=False)

    def __post_init__(self) -> None:
        origin = self.metadata.get("evidence_origin")
        if origin not in {"SQL", "indexed_document", "MCP"}:
            origin = (
                "MCP"
                if "mcp" in self.retrieval_methods
                else "SQL"
                if "sql" in self.retrieval_methods or self.metadata.get("tables")
                else "indexed_document"
            )
        content_type = self.metadata.get("content_type")
        evidence_type = self.metadata.get("evidence_type")
        if evidence_type not in {
            "structured_fact",
            "source_reported_claim",
            "derived_interpretation",
        }:
            evidence_type = (
                "structured_fact"
                if origin == "SQL"
                else "derived_interpretation"
                if content_type in {"image_caption", "table_summary"}
                else "source_reported_claim"
            )

        self.metadata["evidence_origin"] = origin
        self.metadata["evidence_type"] = evidence_type
        for field_name in (
            "title",
            "original_url",
            "publisher",
            "publication_date",
        ):
            if not self.metadata.get(field_name):
                self.metadata[field_name] = "unavailable"
        if not self.metadata.get("retrieval_timestamp"):
            self.metadata["retrieval_timestamp"] = datetime.now(
                india_standard_timezone
            ).isoformat()
        if not self.metadata.get("entity_identity_match_status"):
            self.metadata["entity_identity_match_status"] = (
                "unavailable" if origin == "MCP" else "not_applicable"
            )
        stable_identity = "\x1f".join(
            (
                origin,
                str(self.metadata["original_url"]),
                self.document_id or "",
                self.node_id or "",
                self.source,
                self.text,
                repr(self.metadata.get("tables", [])),
                repr(self.metadata.get("record_primary_keys", {})),
                "\x1e".join(sorted(self.source_references)),
            )
        )
        if not self.metadata.get("evidence_id"):
            self.metadata["evidence_id"] = (
                "EV-" + sha256(stable_identity.encode("utf-8")).hexdigest()
            )
        self.evidence_id = str(self.metadata["evidence_id"])


def evidence_registry_key(evidence: RetrievedEvidence) -> str:
    """Return a stable in-process key for matching evidence across agents."""
    return evidence.evidence_id


class QueryClassification(BaseModel):
    """Validated method selection produced by deterministic or LLM rules."""

    model_config = ConfigDict(extra="forbid")

    query_type: QueryType
    retrieval_methods: list[RetrievalMethod] = Field(min_length=1, max_length=3)
    reason: str = Field(min_length=1, max_length=500)
    exact_match: bool = False

    @model_validator(mode="after")
    def validate_methods(self) -> Self:
        methods = set(self.retrieval_methods)
        if len(methods) != len(self.retrieval_methods):
            raise ValueError("Retrieval methods must be unique.")
        expected_type: QueryType
        if len(methods) > 1:
            expected_type = "hybrid"
        elif methods == {"semantic"}:
            expected_type = "semantic"
        elif methods == {"bm25"}:
            expected_type = "keyword"
        else:
            expected_type = "structured"
        if self.query_type != expected_type:
            raise ValueError("Query type does not match the selected methods.")
        return self


class AnswerQuality(BaseModel):
    """Quality checks the answer model must pass before finalization."""

    model_config = ConfigDict(extra="forbid")

    relevance: bool
    completeness: bool
    evidence_sufficiency: bool
    source_traceability: bool
    output_quality: bool
    evidence_gaps: list[str] = Field(default_factory=list)


class AnswerGenerationDraft(BaseModel):
    """Strict JSON shape requested from the configured answer model."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    quality: AnswerQuality
    citations: list[str] = Field(default_factory=list)


class GeneratedAnswer(BaseModel):
    """Validated grounded answer returned to the query orchestrator."""

    answer: str
    validation_answer: str | None = Field(default=None, exclude=True)
    excerpt_fallback_reason: str | None = Field(default=None, exclude=True)
    evidence_sufficient: bool
    citations: list[str]
    quality: AnswerQuality | None = None


class RAGQueryRequest(BaseModel):
    """A query with its required chat session identifier and retrieval limit."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=default_top_k, ge=1, le=20)
    session_id: UUID = Field(
        description="Use the session_id returned by POST /sessions."
    )
    document_ids: list[UUID] = Field(
        default_factory=list,
        max_length=100,
        description="Uploaded documents to search; an empty list searches all documents.",
    )

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("Document selections must be unique.")
        return value

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip() or not any(character.isalnum() for character in value):
            raise ValueError("Query must contain at least one letter or number.")
        return value


class StructuredQuerySpec(BaseModel):
    """Validated request for read-only structured retrieval."""

    model_config = ConfigDict(extra="forbid")

    target: Literal["document_metadata", "market_data"] = "document_metadata"
    operation: Literal["count", "list"] = "list"
    sort_direction: Literal["asc", "desc"] = "desc"
    status: DocumentStatus | None = None # Filter documents by this status
    exclude_status: DocumentStatus | None = None # Exclude documents with this status
    content_type: str | None = None # Filter documents by this content type
    filename_contains: str | None = None # Filter documents whose filename contains this substring
    created_at_from: date | None = None
    created_at_to: date | None = None

    @field_validator("created_at_from", "created_at_to", mode="before")
    @classmethod
    def parse_dates(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return datetime.strptime(value, "%d-%m-%Y").date()
            except ValueError as error:
                raise ValueError("Date filters must use dd-mm-yyyy format.") from error
        return value

    @field_serializer("created_at_from", "created_at_to")
    def serialize_dates(self, value: date | None) -> str | None:
        return value.strftime("%d-%m-%Y") if value is not None else None


class RetrievalPlan(BaseModel):
    """Validated routing and execution plan for one normalized query."""

    model_config = ConfigDict(extra="forbid")

    query: str
    normalized_query: str
    query_type: QueryType
    retrieval_methods: list[RetrievalMethod] = Field(min_length=1)
    sql_required: bool
    semantic_search_required: bool
    keyword_search_required: bool
    reason: str = Field(min_length=1)
    execution_plan: list[str] = Field(min_length=1)
    structured_query: StructuredQuerySpec | None = None
    exact_match: bool = False

    @model_validator(mode="after")
    def validate_routing(self) -> Self:
        methods = set(self.retrieval_methods)
        if len(methods) != len(self.retrieval_methods):
            raise ValueError("retrieval_methods cannot contain duplicates.")

        if self.sql_required != ("sql" in methods):
            raise ValueError("sql_required must match retrieval_methods.")
        if self.semantic_search_required != ("semantic" in methods):
            raise ValueError(
                "semantic_search_required must match retrieval_methods."
            )
        if self.keyword_search_required != ("bm25" in methods):
            raise ValueError(
                "keyword_search_required must match retrieval_methods."
            )
        if self.sql_required != (self.structured_query is not None):
            raise ValueError(
                "structured_query must be present only when SQL is selected."
            )

        expected_type: QueryType
        if len(methods) > 1:
            expected_type = "hybrid"
        elif methods == {"semantic"}:
            expected_type = "semantic"
        elif methods == {"bm25"}:
            expected_type = "keyword"
        else:
            expected_type = "structured"
        if self.query_type != expected_type:
            raise ValueError("query_type must match retrieval_methods.")
        return self


class SourceCitation(BaseModel):
    """Compact source details for evidence cited in a query answer."""

    citation_id: str
    evidence_id: str
    source_name: str = Field(
        validation_alias=AliasChoices("source_name", "source")
    )
    source_references: list[str] = Field(default_factory=list)
    original_url: str | None = None
    publisher: str | None = None
    publication_date: str | None = None
    evidence_origin: Literal["SQL", "indexed_document", "MCP"]
    evidence_type: Literal[
        "structured_fact",
        "source_reported_claim",
        "derived_interpretation",
    ]
    entity_identity_match_status: str | None = None
    page_number: int | None = None
    excerpt: str


class RetrievalSummary(BaseModel):
    """Concise retrieval plan and evidence-use counts for a query response."""

    model_config = ConfigDict(extra="forbid")

    query_type: QueryType | None = None
    retrieval_methods: list[RetrievalMethod]
    retrieved_evidence_count: int = Field(ge=0)
    cited_evidence_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.cited_evidence_count > self.retrieved_evidence_count:
            raise ValueError("Cited evidence cannot exceed retrieved evidence.")
        return self


class RAGQueryResponse(LLMUsage):
    """Concise answer and traceable citations for one query."""

    query_id: UUID
    session_id: UUID
    query: str
    answer: str | None = Field(
        description="Withheld as null while the answer is pending human review."
    )
    answer_status: AnswerStatus = "ready"
    session_memory_limit: int | None = Field(
        default=None,
        description="Memory window size when this answer fills or rolls the window.",
    )
    evidence_status: EvidenceStatus = Field(
        description="Whether supplied evidence supports the answer."
    )
    citations: list[SourceCitation]
    retrieval_summary: RetrievalSummary
    evaluation: AnswerEvaluation | None = None


class RAGHandoffResponse(LLMUsage):
    """Compact API response returned when an answer is withheld for review."""

    query_id: UUID
    session_id: UUID
    query: str
    answer: None = Field(
        default=None,
        description="Answer text is withheld until human review is complete.",
    )
    answer_status: Literal[
        "pending_human_review", "handoff_notification_failed"
    ]
    handoff_reason: str
    handoff_notification_status: Literal["sent", "failed"]
