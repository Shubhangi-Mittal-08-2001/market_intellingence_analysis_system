"""Track provider attempts for query persistence, logs, and traces."""

import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator, Literal, Sequence

from app.guardrails.query import redact_text
from app.observability.tracing import observation
from app.schema.llm_usage import LLMAttempt, LLMUsage

logger = logging.getLogger(__name__)
_attempts: ContextVar[list[LLMAttempt] | None] = ContextVar("llm_attempts", default=None)


@contextmanager
def collect_llm_usage() -> Iterator[None]:
    token = _attempts.set([])
    try:
        yield
    finally:
        _attempts.reset(token)


def current_llm_usage() -> LLMUsage:
    return summarize_llm_attempts(list(_attempts.get() or ()))


def summarize_llm_attempts(attempts: list[LLMAttempt]) -> LLMUsage:
    successful = [attempt for attempt in attempts if attempt.status == "succeeded"]
    answer = next(
        (attempt for attempt in reversed(successful) if attempt.prompt == "query.answer.generate"),
        None,
    )
    primary = answer
    if primary is None and attempts:
        primary = (successful or attempts)[-1]
    return LLMUsage(
        llm_provider=primary.provider if primary else None,
        llm_model=primary.model if primary else None,
        llm_attempts=attempts,
    )


def _text_preview(text: str, limit: int = 12000) -> dict[str, Any]:
    sample = text if len(text) <= limit else text[:limit // 2] + "\n[truncated]\n" + text[-limit // 2:]
    try:
        safe_text = redact_text(sample)
    except Exception:
        safe_text = "[redaction unavailable]"
    return {"text": safe_text, "characters": len(text), "truncated": len(text) > limit}


def _visible_model_text(prompt: str, text: str) -> dict[str, Any]:
    if prompt.startswith("react."):
        # ReAct stores intermediate reasoning in the same message as tool actions.
        action = re.search(r"(?im)^\s*(?:Action|Answer):", text)
        if action:
            visible = re.split(r"(?im)^\s*Thought:", text[action.start():], maxsplit=1)[0]
            return _text_preview(visible)
        if re.search(r"(?im)^\s*Thought:", text):
            return {"characters": len(text), "reasoning_omitted": True}
    return _text_preview(text)


def model_trace_input(
    messages: Sequence[Any], *, prompt_name: str, timeout: float | None = None,
) -> dict[str, Any]:
    selected = messages if len(messages) <= 12 else [messages[0], *messages[-11:]]
    previews = []
    for message in selected:
        if isinstance(message, dict):
            role, content = message.get("role"), message.get("content")
        else:
            role, content = message.role, message.content
        if isinstance(content, str):
            preview = (
                _visible_model_text(prompt_name, content)
                if role == "assistant"
                else _text_preview(content, limit=12000 if len(selected) <= 2 else 2500)
            )
        elif isinstance(content, list):
            preview = {
                "blocks": [
                    {"type": "text", **_text_preview(block.get("text") or "", limit=4000)}
                    if block.get("type") == "text"
                    else {"type": block.get("type", "unknown"), "payload_omitted": True}
                    for block in content[:10]
                    if isinstance(block, dict)
                ],
                "block_count": len(content),
            }
        else:
            preview = {"content_present": content is not None}
        previews.append({"role": role or "unknown", **preview})
    result = {"messages": previews, "message_count": len(messages)}
    if timeout is not None:
        result["timeout_seconds"] = timeout
    return result


@dataclass
class _ProviderResult:
    model: str
    empty: bool = False
    output: dict[str, Any] | None = None

    def record_response(
        self, prompt_name: str, raw_response: object, content: str | None,
    ) -> None:
        model = getattr(raw_response, "model", None)
        if isinstance(model, str) and model.strip():
            self.model = model.strip()
        self.output = _visible_model_text(prompt_name, content) if content else {"content_present": False}
        choices = getattr(raw_response, "choices", None)
        if choices and getattr(choices[0], "finish_reason", None):
            self.output["finish_reason"] = choices[0].finish_reason
        usage = getattr(raw_response, "usage", None)
        if usage is not None:
            self.output["usage"] = {
                name: count
                for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(count := getattr(usage, name, None), int)
            }


@contextmanager
def observe_llm_attempt(
    prompt: str,
    provider: Literal["azure", "gemini", "ollama"],
    requested_model: str,
    *,
    trace_input: dict[str, Any],
) -> Iterator[_ProviderResult]:
    result = _ProviderResult(requested_model)
    status: Literal["succeeded", "failed", "cancelled"] = "succeeded"
    error_type = None
    with observation(
        f"{prompt}.provider_attempt",
        as_type="generation",
        input=trace_input,
        metadata={"provider": provider, "requested_model": requested_model},
        model=requested_model,
    ) as span:
        try:
            yield result
        except BaseException as error:
            status = "failed" if isinstance(error, Exception) else "cancelled"
            error_type = type(error).__name__
            raise
        finally:
            if result.empty and status == "succeeded":
                status = "failed"
                error_type = "EmptyModelResponse"
            attempt = LLMAttempt(
                prompt=prompt,
                provider=provider,
                model=result.model,
                requested_model=requested_model,
                status=status,
                error_type=error_type,
            )
            attempts = _attempts.get()
            if attempts is not None:
                attempts.append(attempt)
            logger.info(
                "LLM attempt prompt=%s provider=%s model=%s requested_model=%s status=%s error_type=%s",
                prompt, provider, result.model, requested_model, status, error_type,
            )
            if span is not None:
                try:
                    output = {"status": status, "response": result.output or {"content_present": False}}
                    if error_type:
                        output["error_type"] = error_type
                    span.update(model=result.model, output=output)
                except Exception:
                    logger.debug("Could not update LLM attempt trace.", exc_info=True)
