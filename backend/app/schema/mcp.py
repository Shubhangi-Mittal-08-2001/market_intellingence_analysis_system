"""Schemas for MCP-retrieved market-intelligence evidence."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

EvidenceType = Literal[
    "independently_verified_external_fact",
    "reported_claim",
    "derived_interpretation",
]


class ExternalEvidence(BaseModel):
    """A source result with its original provenance and retrieval timestamp."""

    source_name: str = Field(description="Name or title of the original source.")
    url: str = Field(description="Original URL returned by the source search.")
    publication_date: str | None = Field(
        default=None,
        description="Original publication date, when the source provides one.",
    )
    retrieved_information: str = Field(
        description="Source text or retrieved search excerpt; not an agent summary."
    )
    retrieval_timestamp: datetime = Field(
        description="UTC timestamp when the information was retrieved."
    )
    evidence_type: EvidenceType = Field(
        default="reported_claim",
        description=(
            "Evidence classification; web search output is a reported claim "
            "unless independently corroborated."
        ),
    )


class MCPToolResult(BaseModel):
    """Structured MCP output; unavailable services are represented explicitly."""

    available: bool = Field(
        description="Whether the external MCP service returned a response."
    )
    evidence: list[ExternalEvidence] = Field(
        default_factory=list,
        description="Source records with original provenance and retrieval data.",
    )
    error: str | None = Field(
        default=None,
        description="Non-sensitive explanation when retrieval was unavailable.",
    )
