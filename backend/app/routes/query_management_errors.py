"""HTTP error handling for query management operations."""

import logging
from typing import NoReturn

from fastapi import HTTPException

from app.service.query_management.errors import QueryManagementPersistenceError

logger = logging.getLogger(__name__)


def raise_query_management_error(
    error: QueryManagementPersistenceError,
) -> NoReturn:
    logger.error(
        "Query history request failed stage=%s error_type=%s.",
        error.stage,
        type(error).__name__,
    )
    raise HTTPException(status_code=502, detail=error.public_message) from error
