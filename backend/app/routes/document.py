import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Any
from uuid import uuid4

from fastapi import APIRouter, File, UploadFile, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.config.settings import max_file_size, max_file_size_kb, allowed_file_types
from app.schema.upload_document import DocumentUploadResponse
from app.security.security import get_authenticated_user
from app.service.ingestion.document_processing import process_document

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

    tmp_path = None

    try:
        file_extension = Path(file.filename or "").suffix.lower()
        if not file.filename or file_extension not in allowed_file_types:
            logger.warning("[UPLOAD] Invalid file type attempted: %s", file.filename)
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
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if file_size > max_file_size:
            logger.warning("[UPLOAD] File exceeds configured size limit: %s", file.filename)
            raise HTTPException(
                status_code=413,
                detail=f"File size exceeds {max_file_size_kb} KB limit",
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=file_extension,
        ) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

        document_id = uuid4()
        result = await run_in_threadpool(
            process_document,
            tmp_path,
            file.filename,
            str(document_id),
        )

        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            status="processed",
            chunks_created=result["chunks_created"],
            content_types=result["content_types"],
            image_captions_generated=result["image_captions_generated"],
            embeddings_generated=result["embeddings_generated"],
            size_bytes=file_size,
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("[UPLOAD] Unexpected error while processing %s", file.filename)
        raise HTTPException(
            status_code=500,
            detail="Error occurred while processing the document",
        )

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
                logger.debug("[UPLOAD] Cleaned up temporary file: %s", tmp_path)
            except OSError:
                logger.warning("[UPLOAD] Failed to delete temporary file: %s", tmp_path)
