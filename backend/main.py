"""Application entry point and shared logging configuration."""

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.calibration import router as calibration_router
from app.routes.health import router as health_router
from app.routes.document import router as document_router
from app.routes.query import router as query_router
from app.routes.sessions import router as sessions_router
from app.security.security import get_authenticated_user
from app.service.orchestration.graph_diagram import export_graph_diagrams
from app.service.query_management.repository import (
    initialize_query_history_storage,
)
from app.service.retrieval.market_sql_retriever import (
    initialize_market_query_engine,
)
from app.observability.tracing import (
    RequestIdLogFilter,
    RequestTracingMiddleware,
    flush_traces,
)

LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | request_id=%(request_id)s | "
    "%(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

running_on_vercel = os.environ.get("VERCEL") == "1"

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.addFilter(RequestIdLogFilter())
log_handlers: list[logging.Handler] = [console_handler]
if not running_on_vercel:
    logs_dir = Path(__file__).resolve().parent / "app" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(logs_dir / "application.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.addFilter(RequestIdLogFilter())
    log_handlers.append(file_handler)

logging.basicConfig(
    level=logging.DEBUG,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    handlers=log_handlers,
    force=True,  # Override uvicorn's default logging config
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Prepare query dependencies and graph diagrams before accepting requests."""
    logger.info("Application startup")
    if not running_on_vercel:
        await asyncio.to_thread(export_graph_diagrams)
    for component, initializer in (
        ("query_history", initialize_query_history_storage),
        ("market_sql", initialize_market_query_engine),
    ):
        try:
            await asyncio.to_thread(initializer)
        except Exception as error:
            logger.warning(
                "Query dependency warmup failed component=%s; lazy "
                "initialization will be used error_type=%s.",
                component,
                type(error).__name__,
            )
    try:
        yield
    finally:
        flush_traces()
        logger.info("Application shutdown")


app = FastAPI(
    title="Market and Competitive Intelligence API",
    description="Backend API for the Market and Competitive Intelligence System.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get(
            "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,https://shubhangi-mittal-08-2001.github.io"
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
app.add_middleware(RequestTracingMiddleware)
app.include_router(health_router, tags=["Health"])
app.include_router(
    document_router,
    tags=["Documents"],
    dependencies=[Depends(get_authenticated_user)],
)
app.include_router(
    calibration_router,
    dependencies=[Depends(get_authenticated_user)],
)
app.include_router(
    query_router,
    dependencies=[Depends(get_authenticated_user)],
)
app.include_router(
    sessions_router,
    dependencies=[Depends(get_authenticated_user)],
)


def main() -> None:
    """Start the API using the Uvicorn development server."""
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_config=None,
    )


if __name__ == "__main__":
    main()
