"""Request-local progress signals with no query or evidence content."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Literal

QueryStage = Literal[
    "validate", "scope", "mixed_scope", "scope_reply", "context", "plan",
    "documents", "keyword_documents", "hybrid_documents", "records", "public",
    "competitor_analysis", "market_analysis", "pricing_analysis",
    "specialist_plan", "specialist_analyze", "specialist_check",
    "draft", "evaluate", "review", "finalize",
]
progress_listener: ContextVar[Callable[[QueryStage], None] | None] = ContextVar(
    "query_progress_listener", default=None,
)
tool_options_listener: ContextVar[Callable[[list[QueryStage]], None] | None] = ContextVar(
    "query_tool_options_listener", default=None,
)


def report_progress(stage: QueryStage) -> None:
    listener = progress_listener.get()
    if listener is not None:
        listener(stage)


def report_tool_options(options: list[QueryStage]) -> None:
    listener = tool_options_listener.get()
    if listener is not None:
        listener(options)
