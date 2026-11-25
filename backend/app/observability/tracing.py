"""Optional Langfuse request and operation tracing helpers."""

from contextlib import contextmanager
from contextvars import ContextVar, Token
import asyncio
import logging
import re
from threading import Lock
from time import perf_counter
from typing import Any, Generator
from uuid import uuid4

from app.config.settings import (
    langfuse_enabled,
    langfuse_host,
    langfuse_public_key,
    langfuse_secret_key,
)
from app.guardrails.query import redact_payload

logger = logging.getLogger(__name__)
request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)
_langfuse_client: Any = None
_langfuse_unavailable = False
_client_lock = Lock()
_flush_lock = Lock()


class _Observation:
    """Track meaningful fields and isolate tracing errors from application work."""

    def __init__(self, span: Any):
        self._span = span
        self.input: Any = None
        self.output: Any = None
        self.metadata: dict[str, Any] = {}

    def update(self, **updates: Any) -> None:
        for key in ("input", "output"):
            if updates.get(key) is None:
                updates.pop(key, None)
            else:
                setattr(self, key, updates[key])
        if "metadata" in updates:
            self.metadata.update(updates["metadata"])
            updates["metadata"] = self.metadata
        try:
            self._span.update(**updates)
        except Exception:
            logger.debug("Could not update Langfuse observation.", exc_info=True)


_current_observation: ContextVar[_Observation | None] = ContextVar("observation", default=None)
_request_observation: ContextVar[_Observation | None] = ContextVar("request_observation", default=None)


class RequestIdLogFilter(logging.Filter):
    """Attach the active HTTP request ID to every application log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_context.get() or "-"
        return True


def tracing_enabled() -> bool:
    """Return true only when tracing is enabled and credentials are configured."""
    return bool(langfuse_enabled and langfuse_public_key and langfuse_secret_key)


def _mask_trace_data(data: Any) -> Any:
    try:
        return redact_payload(data, redact_keys=True)
    except Exception:
        logger.debug("Could not redact trace payload.", exc_info=True)
        return {"redaction_status": "unavailable"}


def get_langfuse_client() -> Any:
    """Get the shared Langfuse client, or None when the SDK is unavailable."""
    global _langfuse_client, _langfuse_unavailable
    if not tracing_enabled() or _langfuse_unavailable:
        return None
    if _langfuse_client is None:
        with _client_lock:
            if _langfuse_client is None and not _langfuse_unavailable:
                try:
                    from langfuse import Langfuse

                    _langfuse_client = Langfuse(
                        public_key=langfuse_public_key,
                        secret_key=langfuse_secret_key,
                        base_url=langfuse_host,
                        mask=_mask_trace_data,
                    )
                except ImportError:
                    _langfuse_unavailable = True
                    logger.warning(
                        "Langfuse tracing is enabled but the package is unavailable."
                    )
                except Exception:
                    logger.exception(
                        "Could not initialize Langfuse; requests will continue "
                        "without traces."
                    )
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
) -> Generator[Any, None, None]:
    """Create a nested Langfuse observation while keeping tracing non-fatal."""
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    trace_input = input if input is not None else {"operation": name}
    options: dict[str, Any] = {
        "name": name,
        "as_type": as_type,
        "input": trace_input,
        "metadata": metadata or {},
    }
    if model and as_type in {"generation", "embedding"}:
        options["model"] = model
    elif model:
        options["metadata"] = {**options["metadata"], "configured_model": model}

    try:
        manager = client.start_as_current_observation(**options)
        current = _Observation(manager.__enter__())
    except Exception:
        logger.exception("Could not start Langfuse observation: %s", name)
        yield None
        return

    current.input = trace_input
    current.metadata = dict(options["metadata"])
    token = _current_observation.set(current)
    try:
        yield current
    except BaseException as error:
        detail = {"error_type": type(error).__name__}
        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int):
            detail["status_code"] = status_code
        if current.output is None:
            detail["status"] = "failed" if isinstance(error, Exception) else "cancelled"
        previous = current.output
        if isinstance(previous, dict):
            detail = {**previous, **detail}
        elif previous is not None:
            detail["result"] = previous
        current.update(level="ERROR", status_message=type(error).__name__, output=detail)
        raise
    finally:
        if current.output is None:
            current.update(output={"status": "completed"})
        _current_observation.reset(token)
        try:
            manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Could not close Langfuse observation: %s", name)


def flush_traces() -> None:
    """Flush queued observations safely after requests and at shutdown."""
    with _flush_lock:
        client = get_langfuse_client()
        if client is None:
            return
        try:
            client.flush()
            logger.debug("Flushed Langfuse observations.")
        except Exception:
            logger.exception("Failed to flush Langfuse observations.")


def update_current_observation(**updates: Any) -> None:
    """Update the active Langfuse observation without affecting the request."""
    current = _current_observation.get()
    if current is not None:
        current.update(**updates)


def update_request_observation(**updates: Any) -> None:
    """Attach application results to the HTTP trace without changing its children."""
    root = _request_observation.get()
    if root is not None:
        for key in ("input", "output"):
            previous = getattr(root, key)
            if isinstance(previous, dict) and isinstance(updates.get(key), dict):
                updates[key] = {**previous, **updates[key]}
        root.update(**updates)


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
        started_at = perf_counter()
        headers_sent = False
        logger.info("HTTP request started method=%s.", method)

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
                f"http {method}",
                input={"method": method, "request_id": request_id},
                metadata={"http.method": method, "request_id": request_id},
            ) as root:
                root_token = _request_observation.set(root)
                try:
                    await self.app(scope, receive, traced_send)
                except Exception as error:
                    if not headers_sent:
                        status_code = 500
                    if root is not None:
                        root.update(output={**(root.output or {}), "error_type": type(error).__name__})
                    raise
                finally:
                    _request_observation.reset(root_token)
                    if root is not None:
                        route = scope.get("route")
                        route_template = getattr(route, "path", "<unmatched>")
                        level = "ERROR" if status_code >= 500 else "WARNING" if status_code >= 400 else "DEFAULT"
                        output = {
                            **(root.output or {}),
                            "status_code": status_code,
                            "request_id": request_id,
                            "response_started": headers_sent,
                        }
                        guardrail_rejection = scope.get("state", {}).get("guardrail_rejection")
                        if guardrail_rejection is not None:
                            output["detail"] = guardrail_rejection
                        root.update(
                            level=level,
                            status_message=f"HTTP {status_code}",
                            input={**root.input, "route": route_template},
                            metadata={"http.route": route_template},
                            output=output,
                        )
        finally:
            route = scope.get("route")
            route_template = getattr(route, "path", "<unmatched>")
            completion_level = (
                logging.ERROR
                if status_code >= 500
                else logging.WARNING
                if status_code >= 400
                else logging.INFO
            )
            logger.log(
                completion_level,
                "HTTP request completed method=%s route=%s status_code=%d "
                "elapsed_ms=%.1f.",
                method,
                route_template,
                status_code,
                (perf_counter() - started_at) * 1000,
            )
            if not headers_sent:
                logger.debug("Request %s completed without an HTTP response start.", request_id)
            try:
                if tracing_enabled():
                    await asyncio.to_thread(flush_traces)
            except Exception:
                logger.exception("Could not flush traces for request %s.", request_id)
            finally:
                request_id_context.reset(context_token)
