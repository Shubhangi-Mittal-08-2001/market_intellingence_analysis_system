"""Optional Langfuse request and operation tracing helpers."""

from contextlib import contextmanager
from contextvars import ContextVar, Token
import logging
import re
from typing import Any, Iterator
from uuid import uuid4

from app.config.settings import (
    langfuse_enabled,
    langfuse_public_key,
    langfuse_secret_key,
)

logger = logging.getLogger(__name__)
request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)
_langfuse_client: Any = None
_langfuse_unavailable = False


def tracing_enabled() -> bool:
    """Return true only when tracing is enabled and credentials are configured."""
    return bool(langfuse_enabled and langfuse_public_key and langfuse_secret_key)


def get_langfuse_client() -> Any:
    """Get the shared Langfuse client, or None when the SDK is unavailable."""
    global _langfuse_client, _langfuse_unavailable
    if not tracing_enabled() or _langfuse_unavailable:
        return None
    if _langfuse_client is None:
        try:
            from langfuse import get_client

            _langfuse_client = get_client()
        except ImportError:
            _langfuse_unavailable = True
            logger.warning("Langfuse tracing is enabled but the langfuse package is unavailable.")
        except Exception:
            logger.exception("Could not initialize Langfuse; request processing will continue without traces.")
            _langfuse_unavailable = True
    return _langfuse_client


@contextmanager
def observation(
    name: str,
    *,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    as_type: str = "span",
    model: str | None = None,
) -> Iterator[Any]:
    """Create a nested Langfuse observation while keeping tracing non-fatal."""
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    options: dict[str, Any] = {
        "name": name,
        "as_type": as_type,
        "metadata": metadata or {},
    }
    if input is not None:
        options["input"] = input
    if model:
        options["model"] = model

    try:
        manager = client.start_as_current_observation(**options)
        current = manager.__enter__()
    except Exception:
        logger.exception("Could not start Langfuse observation: %s", name)
        yield None
        return

    try:
        yield current
    except Exception as error:
        try:
            current.update(level="ERROR", status_message=type(error).__name__)
        except Exception:
            logger.debug("Could not update failed Langfuse observation.", exc_info=True)
        try:
            manager.__exit__(type(error), error, error.__traceback__)
        except Exception:
            logger.exception("Could not close failed Langfuse observation: %s", name)
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Could not close Langfuse observation: %s", name)


def flush_traces() -> None:
    """Flush queued observations during application shutdown."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        logger.exception("Failed to flush Langfuse observations.")


class RequestTracingMiddleware:
    """Create one root trace around each HTTP request and response lifecycle."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied_request_id = next(
            (
                value.decode("latin-1")
                for key, value in scope.get("headers", [])
                if key.lower() == b"x-request-id"
            ),
            "",
        )
        request_id = (
            supplied_request_id
            if len(supplied_request_id) <= 128
            and re.fullmatch(r"[A-Za-z0-9._-]+", supplied_request_id)
            else str(uuid4())
        )
        context_token: Token[str | None] = request_id_context.set(request_id)
        status_code = 500
        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "")
        headers_sent = False

        async def traced_send(message: dict[str, Any]) -> None:
            nonlocal status_code, headers_sent
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("latin-1", errors="replace")))
                message["headers"] = headers
                headers_sent = True
            await send(message)

        try:
            with observation(
                f"http {method} {path}",
                input={"method": method, "path": path, "request_id": request_id},
                metadata={"http.method": method, "http.route": path, "request_id": request_id},
            ) as root:
                try:
                    await self.app(scope, receive, traced_send)
                except Exception as error:
                    status_code = 500
                    if root is not None:
                        root.update(level="ERROR", status_message=type(error).__name__)
                    raise
                finally:
                    if root is not None:
                        route = scope.get("route")
                        route_template = getattr(route, "path", path)
                        level = "ERROR" if status_code >= 500 else "WARNING" if status_code >= 400 else "DEFAULT"
                        root.update(
                            level=level,
                            status_message=f"HTTP {status_code}",
                            metadata={"http.route": route_template},
                            output={"status_code": status_code, "request_id": request_id},
                        )
        finally:
            if not headers_sent:
                logger.debug("Request %s completed without an HTTP response start.", request_id)
            request_id_context.reset(context_token)
