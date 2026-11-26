"""Classify incoming queries before retrieval."""

import logging
from typing import Literal

from langfuse import get_client
from pydantic import BaseModel, ConfigDict, Field

from app.config.llm import chat_completion
from app.config.settings import azure_llm_deployment
from app.observability.tracing import observation

logger = logging.getLogger(__name__)


def _provider_error_detail(error: Exception) -> str:
    """Extract a bounded provider error body when the SDK exposes one."""
    body = getattr(error, "body", None)
    if body is None:
        response = getattr(error, "response", None)
        if response is not None:
            try:
                body = response.json()
            except Exception:
                body = getattr(response, "text", None)
    return str(body or error)[:1000]


_OUT_OF_SCOPE_REPLY = (
    "I can help with product market-entry and launch research, customer "
    "segments, and related market dynamics and trends. This request is outside "
    "that scope."
)


class QueryScopeDecision(BaseModel):
    """First-step scope decision, independent of session memory."""
    model_config = ConfigDict(extra="forbid")

    disposition: Literal["in_scope", "mixed", "blocked", "out_of_scope", "unavailable"]
    research_excerpts: list[str] = Field(default_factory=list, max_length=20)
    response: str | None = Field(default=None, max_length=1200)

    def mixed_parts(self, original: str) -> tuple[str, str]:
        """Return the classified research and the text outside its excerpts."""
        cursor = 0
        research = []
        skipped = []
        for excerpt in self.research_excerpts:
            excerpt = excerpt.strip()
            start = original.find(excerpt, cursor)
            if not excerpt or start == -1:
                raise ValueError("Scope classifier returned an invalid research excerpt.")
            skipped.append(original[cursor:start])
            cursor = start + len(excerpt)
            research.append(excerpt)
        skipped.append(original[cursor:])
        ignored = "\n".join(
            part.strip() for part in skipped if any(char.isalnum() for char in part)
        )
        if not research or not ignored:
            raise ValueError("A mixed request must contain research and unrelated text.")
        return "\n".join(research), ignored


def classify_query_scope(query: str) -> QueryScopeDecision:
    """Classify every new query before retrieval, without reading session memory."""
    prompt_name = "QUERY_CLASSIFY_SCOPE"
    failure_stage = "prompt_fetch"
    with observation(
        "query.scope.classify",
        as_type="generation",
        input={"query": query},
        metadata={"step": "initial_scope_gate"},
        model=azure_llm_deployment,
    ) as span:
        try:
            prompt = get_client().get_prompt(
                name=prompt_name,
                type="chat",
                label="production",
            )
            logger.info("Fetched Langfuse scope prompt name=%s label=production.", prompt_name)
            failure_stage = "prompt_compile"
            messages = prompt.compile(query=query)
            if (
                len(messages) != 2
                or messages[0].get("role") != "system"
                or not isinstance(messages[0].get("content"), str)
                or not messages[0]["content"].strip()
                or messages[1].get("role") != "user"
                or messages[1].get("content") != query
            ):
                raise ValueError("Scope prompt must compile to system instructions and the original user query.")
            failure_stage = "request"
            response = chat_completion(
                "query.scope.classify",
                messages=messages,
                response_format={"type": "json_object"},
                max_completion_tokens=1200,
            )
            choice = response.choices[0]
            failure_stage = "response_content"
            content = choice.message.content
            if not content:
                raise ValueError(
                    "Scope classifier returned no content "
                    f"(finish_reason={choice.finish_reason!r})."
                )
            failure_stage = "response_validation"
            decision = QueryScopeDecision.model_validate_json(content)
            if decision.disposition == "unavailable":
                raise ValueError("Scope classifier returned an unexpected disposition.")
            if decision.disposition == "mixed":
                decision.mixed_parts(query)
            decision.response = (
                _OUT_OF_SCOPE_REPLY if decision.disposition == "out_of_scope" else None
            )
            if span is not None:
                span.update(output=decision.model_dump(mode="json"))
            logger.info(
                "Query scope classified disposition=%s query_length=%d.",
                decision.disposition,
                len(query),
            )
            return decision
        except Exception as error:
            logger.warning(
                "Query scope classification failed stage=%s error_type=%s.",
                failure_stage,
                type(error).__name__,
            )
            if span is not None:
                span.update(
                    level="ERROR",
                    status_message=f"scope_classification_{failure_stage}",
                    output={"disposition": "unavailable"},
                )
            return QueryScopeDecision(
                disposition="unavailable",
                response=(
                    "The scope check is temporarily "
                    "unavailable. Please try again in a moment, or come back "
                    "later."
                ),
            )
