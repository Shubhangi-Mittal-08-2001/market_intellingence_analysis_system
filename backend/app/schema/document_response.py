"""Response models for document listing and retrieval."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_serializer


class DocumentSummaryResponse(BaseModel):
    """Document metadata used to display a user's uploads and open a document."""

    document_id: UUID
    filename: str
    content_type: str
    status: Literal["processing", "processed", "failed"]
    active_status: bool
    created_at: datetime
    updated_at: datetime
    size_bytes: int
    chunks_created: int = Field(
        description=(
            "Number of indexed searchable nodes, including text chunks, "
            "table content, and image captions."
        )
    )
    content_types: dict[str, int]
    image_captions_generated: int
    embeddings_generated: int

    @field_serializer("created_at", "updated_at")
    def serialize_dates(self, value: datetime) -> str:
        return value.strftime("%d-%m-%Y")
