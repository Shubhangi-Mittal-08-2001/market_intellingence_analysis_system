"""Application entry point and shared logging configuration."""

from contextlib import asynccontextmanager
import logging

import uvicorn
from fastapi import Depends, FastAPI

from app.routes.health import router as health_router
from app.routes.document import router as document_router
from app.security.security import get_authenticated_user

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    force=True,  # Override uvicorn's default logging config
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Log application startup and shutdown events."""
    logger.info("Application startup")
    try:
        yield
    finally:
        logger.info("Application shutdown")


app = FastAPI(
    title="Market and Competitive Intelligence API",
    description="Backend API for the Market and Competitive Intelligence System.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(health_router, tags=["Health"])
app.include_router(
    document_router,
    tags=["Documents"],
    dependencies=[Depends(get_authenticated_user)],
)


def main() -> None:
    """Start the API using the Uvicorn development server."""
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_config=None,
    )


if __name__ == "__main__":
    main()
