"""Schemas for uploaded documents."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    """Result and processing statistics for an uploaded document."""

    document_id: UUID = Field(..., description="Unique identifier assigned to the document.")
    filename: str = Field(..., description="Original filename supplied with the upload.")
    status: Literal["processed", "already_processed"] = Field(
        ..., description="Processing status of the uploaded document."
    )
    duplicate: bool = Field(
        default=False,
        description="Whether this upload matched an existing document and skipped ingestion.",
    )
    chunks_created: int = Field(
        ...,
        ge=0,
        description=(
            "Number of indexed searchable nodes, including text chunks, "
            "table content, and image captions."
        ),
    )
    content_types: dict[str, int] = Field(..., description="Number of chunks created for each content type.")
    image_captions_generated: int = Field(
        ..., ge=0, description="Number of image captions generated."
    )
    embeddings_generated: int = Field(
        ..., ge=0, description="Number of text embeddings generated."
    )
    size_bytes: int = Field(..., ge=0, description="Uploaded document size in bytes.")
