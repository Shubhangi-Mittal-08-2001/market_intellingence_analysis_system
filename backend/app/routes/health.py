"""Health check route."""

from fastapi import APIRouter
from app.observability.tracing import observation

router = APIRouter()


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Return a simple application health status."""
    with observation("health.check", input={"endpoint": "/health"}) as span:
        result = {"status": "ok"}
        if span is not None:
            span.update(output=result)
        return result
