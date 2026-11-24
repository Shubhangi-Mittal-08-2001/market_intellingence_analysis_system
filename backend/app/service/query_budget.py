"""Per-request wall-clock budget shared by synchronous query stages."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging
from time import monotonic
from typing import Any, Generator

from app.config.settings import (
    embedding_timeout_seconds,
    llm_timeout_seconds,
    query_deadline_seconds,
)

logger = logging.getLogger(__name__)

QUERY_DEADLINE_SECONDS = query_deadline_seconds
LLM_TIMEOUT_SECONDS = llm_timeout_seconds
EMBEDDING_TIMEOUT_SECONDS = embedding_timeout_seconds


class QueryBudgetExceeded(TimeoutError):
    """Raised when a query has too little budget left to start another call."""


@dataclass(frozen=True)
class QueryBudget:
    deadline: float

    def timeout(self, maximum: float, stage: str) -> float:
        remaining = self.deadline - monotonic()
        if remaining <= 0.1:
            logger.warning(
                "Query deadline exhausted stage=%s requested_timeout_seconds=%.2f "
                "remaining_seconds=%.3f.",
                stage,
                maximum,
                remaining,
            )
            raise QueryBudgetExceeded("The query time budget is exhausted.")
        return min(maximum, remaining)


_current_budget: ContextVar[QueryBudget | None] = ContextVar(
    "query_budget",
    default=None,
)


@contextmanager
def query_budget(seconds: float) -> Generator[QueryBudget, None, None]:
    with query_budget_until(monotonic() + seconds) as budget:
        yield budget


@contextmanager
def query_budget_until(deadline: float) -> Generator[QueryBudget, None, None]:
    budget = QueryBudget(deadline)
    token = _current_budget.set(budget)
    try:
        yield budget
    finally:
        _current_budget.reset(token)


def current_query_budget() -> QueryBudget | None:
    return _current_budget.get()


def request_timeout(maximum: float, *, stage: str = "unspecified") -> float:
    budget = current_query_budget()
    return budget.timeout(maximum, stage) if budget is not None else maximum


def remaining_seconds() -> float | None:
    budget = current_query_budget()
    return max(0.0, budget.deadline - monotonic()) if budget is not None else None


def set_local_statement_timeout(
    connection: Any,
    maximum_seconds: float = 10.0,
) -> None:
    remaining = remaining_seconds()
    timeout = (
        maximum_seconds
        if remaining is None
        else min(maximum_seconds, max(0.1, remaining))
    )
    timeout_ms = max(100, int(timeout * 1000))
    connection.exec_driver_sql(
        f"SET LOCAL statement_timeout = '{timeout_ms}ms'"
    )
