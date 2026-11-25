from datetime import date, datetime
import hashlib
import logging
import mimetypes
import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Literal
from urllib.parse import quote
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool

from app.config.settings import max_file_size, max_file_size_kb, allowed_file_types
from app.schema.document_response import DocumentSummaryResponse
from app.schema.upload_document import DocumentUploadResponse
from app.security.security import get_authenticated_user
from app.service.document_management.repository import (
    get_user_document,
    list_user_documents,
    mark_document_failed,
    mark_document_processed,
    reserve_document,
)
from app.service.ingestion.document_processing import (
    deactivate_document_nodes,
    process_document,
)
from app.observability.llm_usage import collect_llm_usage, current_llm_usage
from app.schema.llm_usage import LLMAttempt
from app.observability.tracing import observation, update_current_observation

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
):
    """
    Upload a document for parsing, chunking, and multimodal enrichment.

    Authentication is required when `AUTH_ENABLED=true` in the environment.

    Accepted extensions and maximum size are configured in .env. The response
    is returned after processing and vector-store persistence complete.
    """
    logger.info(
        "[UPLOAD] Upload initiated by user %s: %s",
        current_user.get("user_id"),
        file.filename,
    )
    update_current_observation(
        input={
            "filename": file.filename,
            "declared_content_type": file.content_type,
            "user_id": str(current_user.get("user_id", "anonymous")),
            "max_file_size_bytes": max_file_size,
        }
    )

    tmp_path = None
    document_id = None
    content_sha256 = None
    reserved = False
    retry = False
    previous_document_ids: list[str] = []
    llm_attempts: list[LLMAttempt] = []

    try:
        file_extension = Path(file.filename or "").suffix.lower()
        with observation(
            "documents.upload.validate_and_read",
            input={
                "filename": file.filename,
                "file_extension": file_extension,
                "declared_content_type": file.content_type,
            },
            metadata={"file_extension": file_extension},
        ) as span:
            if not file.filename or file_extension not in allowed_file_types:
                logger.warning(
                    "[UPLOAD] Invalid file type attempted: %s",
                    file.filename,
                )
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Only files with extensions "
                        f"{', '.join(allowed_file_types)} are supported"
                    ),
                )

            content = await file.read(max_file_size + 1)
            file_size = len(content)
            if not content:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty.",
                )
            if file_size > max_file_size:
                logger.warning(
                    "[UPLOAD] File exceeds configured size limit: %s",
                    file.filename,
                )
                raise HTTPException(
                    status_code=413,
                    detail=f"File size exceeds {max_file_size_kb} KB limit",
                )
            content_sha256 = hashlib.sha256(content).hexdigest()
            if span is not None:
                span.update(
                    output={
                        "filename": file.filename,
                        "file_extension": file_extension,
                        "size_bytes": file_size,
                        "sha256": content_sha256,
                        "content_type": file.content_type
                        or mimetypes.guess_type(file.filename)[0]
                        or "application/octet-stream",
                    }
                )

        document_id = uuid4()
        content_type = mimetypes.guess_type(file.filename)[0] or file.content_type
        content_type = content_type or "application/octet-stream"
        upload_input = {
            "filename": file.filename,
            "file_extension": file_extension,
            "content_type": content_type,
            "size_bytes": file_size,
            "sha256": content_sha256,
        }
        with observation(
            "documents.upload.reserve",
            input=upload_input,
            metadata={
                "filename": file.filename,
                "file_extension": file_extension,
                "size_bytes": file_size,
            },
        ) as span:
            (
                reserved,
                retry,
                existing_document,
                previous_document_ids,
            ) = await run_in_threadpool(
                reserve_document,
                document_id=str(document_id),
                user_id=str(current_user.get("user_id", "anonymous")),
                content_hash=content_sha256,
                filename=file.filename,
                content_type=content_type,
                file_data=content,
            )
            if reserved:
                document_id = UUID(existing_document["document_id"])
            if span is not None:
                span.update(output={
                    "reserved": reserved,
                    "retry": retry,
                    "status": existing_document["status"],
                    "document_id": existing_document["document_id"],
                    "duplicate": not reserved,
                    "previous_document_ids": previous_document_ids,
                })
        if not reserved:
            if existing_document["status"] == "processing":
                raise HTTPException(
                    status_code=409,
                    detail="This document is already being processed.",
                )
            if existing_document["status"] == "failed":
                raise HTTPException(
                    status_code=409,
                    detail="The failed document could not be reserved for retry.",
                )
            duplicate_response = DocumentUploadResponse(
                document_id=existing_document["document_id"],
                filename=existing_document["filename"],
                status="already_processed",
                duplicate=True,
                chunks_created=existing_document["chunks_created"],
                content_types=existing_document["content_types"],
                image_captions_generated=existing_document[
                    "image_captions_generated"
                ],
                embeddings_generated=existing_document["embeddings_generated"],
                size_bytes=existing_document["size_bytes"],
            )
            update_current_observation(
                output=duplicate_response.model_dump(mode="json")
            )
            return duplicate_response

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=file_extension,
        ) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

        if retry:
            with observation(
                "documents.upload.deactivate_previous_vectors",
                input={"document_ids": previous_document_ids},
            ) as span:
                deactivated_nodes = await run_in_threadpool(
                    deactivate_document_nodes, previous_document_ids
                )
                if span is not None:
                    span.update(output={"deactivated_nodes": deactivated_nodes})

        with observation(
            "documents.upload.process",
            input={
                **upload_input,
                "document_id": str(document_id),
            },
            metadata={
                "filename": file.filename,
                "document_id": str(document_id),
                "file_extension": file_extension,
                "size_bytes": file_size,
            },
        ) as span:
            with collect_llm_usage():
                try:
                    result = await run_in_threadpool(
                        process_document,
                        tmp_path,
                        file.filename,
                        str(document_id),
                        str(current_user.get("user_id", "anonymous")),
                    )
                finally:
                    llm_attempts = current_llm_usage().llm_attempts
            if span is not None:
                span.update(output={
                    "filename": result["filename"],
                    "size_bytes": result["size_bytes"],
                    "chunks_created": result["chunks_created"],
                    "content_types": result["content_types"],
                    "image_captions_generated": result["image_captions_generated"],
                    "embeddings_generated": result["embeddings_generated"],
                    "pages_processed": result["pages_processed"],
                    "tables_processed": result["tables_processed"],
                    "page_previews": result["page_previews"],
                    "chunk_previews": result["chunk_previews"],
                    "image_caption_previews": result["image_caption_previews"],
                })

        with observation(
            "documents.upload.persist_status",
            input={"document_id": str(document_id)},
        ) as span:
            await run_in_threadpool(
                mark_document_processed, str(document_id), result, llm_attempts=llm_attempts,
            )
            if span is not None:
                span.update(
                    output={
                        "status": "processed",
                        "document_id": str(document_id),
                        "chunks_created": result["chunks_created"],
                        "embeddings_generated": result["embeddings_generated"],
                    }
                )

        upload_response = DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            status="processed",
            duplicate=False,
            chunks_created=result["chunks_created"],
            content_types=result["content_types"],
            image_captions_generated=result["image_captions_generated"],
            embeddings_generated=result["embeddings_generated"],
            size_bytes=file_size,
        )
        update_current_observation(
            output=upload_response.model_dump(mode="json")
        )
        return upload_response

    except HTTPException as error:
        update_current_observation(
            output={
                "status": "rejected",
                "status_code": error.status_code,
                "detail": error.detail,
                "filename": file.filename,
            }
        )
        raise

    except Exception as error:
        update_current_observation(
            output={
                "status": "failed",
                "error_type": type(error).__name__,
                "filename": file.filename,
                "document_id": str(document_id) if document_id else None,
            }
        )
        logger.exception("[UPLOAD] Unexpected error while processing %s", file.filename)
        if reserved and document_id is not None:
            try:
                with observation(
                    "documents.upload.failure_cleanup",
                    input={"document_id": str(document_id)},
                ) as span:
                    try:
                        deactivated_nodes = await run_in_threadpool(
                            deactivate_document_nodes,
                            [str(document_id)],
                        )
                    finally:
                        await run_in_threadpool(
                            mark_document_failed,
                            str(document_id),
                            llm_attempts=llm_attempts,
                        )
                    if span is not None:
                        span.update(
                            output={
                                "deactivated_nodes": deactivated_nodes,
                                "status": "failed",
                            }
                        )
            except Exception:
                logger.exception(
                    "[UPLOAD] Failed to deactivate vectors or mark document %s as failed",
                    document_id,
                )
        raise HTTPException(
            status_code=500,
            detail="Error occurred while processing the document",
        ) from error

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
                logger.debug("[UPLOAD] Cleaned up temporary file: %s", tmp_path)
            except OSError:
                logger.warning("[UPLOAD] Failed to delete temporary file: %s", tmp_path)


@router.get("/documents", response_model=list[DocumentSummaryResponse])
async def list_documents(
    status: Literal["processing", "processed", "failed"] | None = None,
    filename: str | None = None,
    content_type: str | None = None,
    created_at_from: str | None = None,
    created_at_to: str | None = None,
    limit: int = Query(default=10, ge=1, le=20),
    offset: int = Query(default=0, ge=0),
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> list[DocumentSummaryResponse]:
    """List the authenticated user's documents with filters and pagination."""
    parsed_created_at_from = _parse_date_filter(created_at_from, "created_at_from")
    parsed_created_at_to = _parse_date_filter(created_at_to, "created_at_to")
    if (
        parsed_created_at_from is not None
        and parsed_created_at_to is not None
        and parsed_created_at_from > parsed_created_at_to
    ):
        raise HTTPException(
            status_code=422,
            detail="created_at_from must be on or before created_at_to.",
        )

    with observation(
        "documents.list",
        input={
            "status": status,
            "filename_filter_present": filename is not None,
            "content_type_filter_present": content_type is not None,
            "date_filter_present": (
                parsed_created_at_from is not None
                or parsed_created_at_to is not None
            ),
            "limit": limit,
            "offset": offset,
        },
    ) as span:
        documents = await run_in_threadpool(
            list_user_documents,
            str(current_user.get("user_id", "anonymous")),
            status=status,
            filename=filename,
            content_type=content_type,
            created_at_from=parsed_created_at_from,
            created_at_to=parsed_created_at_to,
            limit=limit,
            offset=offset,
        )
        if span is not None:
            span.update(output={"document_count": len(documents)})
        return documents


def _parse_date_filter(value: str | None, parameter_name: str) -> date | None:
    if value is None:
        return None
    try:
        parsed_value = datetime.strptime(value, "%d-%m-%Y").date()
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=f"{parameter_name} must use dd-mm-yyyy format.",
        ) from error
    if parsed_value.strftime("%d-%m-%Y") != value:
        raise HTTPException(
            status_code=422,
            detail=f"{parameter_name} must use dd-mm-yyyy format.",
        )
    return parsed_value


@router.get("/documents/{document_id}/content")
async def view_document(
    document_id: str,
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> Response:
    """Open the original uploaded document, restricted to its owner."""
    with observation(
        "documents.content.retrieve",
        input={"document_id": document_id},
    ) as span:
        document = await run_in_threadpool(
            get_user_document,
            str(current_user.get("user_id", "anonymous")),
            document_id,
        )
        if span is not None:
            span.update(output={"found": document is not None})
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    filename = document["filename"].replace("\r", "").replace("\n", "")
    encoded_filename = quote(filename, safe="")
    return Response(
        content=document["file_data"],
        media_type=document["content_type"],
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{encoded_filename}",
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
