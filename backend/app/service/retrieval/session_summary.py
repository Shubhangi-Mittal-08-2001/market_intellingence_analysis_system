"""Generate and save summaries of completed session turns."""

import json
import logging
from uuid import UUID

from langfuse import get_client

from app.config.llm import chat_completion
from app.guardrails.query import redact_text
from app.service.query_management.session_repository import append_session_summary

logger = logging.getLogger(__name__)


def store_completed_turn_summary(
    *, session_id: UUID, user_id: str, query_id: UUID, query: str, answer: str,
) -> None:
    """Generate and save one compact turn summary after the response is sent."""
    prompt_name = "SESSION_SUMMARY"
    failure_stage = "prompt_fetch"
    try:
        prompt = get_client().get_prompt(
            name=prompt_name,
            type="chat",
            label="production",
        )
        logger.info(
            "Fetched Langfuse session summary prompt name=%s label=production.",
            prompt_name,
        )
        failure_stage = "prompt_compile"
        turn = json.dumps({"query": redact_text(query), "answer": answer}, ensure_ascii=False)
        messages = prompt.compile(turn=turn)
        if (
            len(messages) != 2
            or messages[0].get("role") != "system"
            or not isinstance(messages[0].get("content"), str)
            or not messages[0]["content"].strip()
            or messages[1].get("role") != "user"
            or messages[1].get("content") != turn
        ):
            raise ValueError("Session summary prompt must contain system instructions and the turn JSON.")

        failure_stage = "generation"
        response = chat_completion(
            "query.session.summarize",
            prefer_ollama=True,
            messages=messages,
        )
        content = response.choices[0].message.content if response.choices else None
        summary = redact_text(" ".join((content or "").split()))[:500].strip()
        if summary:
            failure_stage = "storage"
            append_session_summary(
                session_id=session_id, user_id=user_id, query_id=query_id, summary=summary,
            )
    except Exception as error:
        logger.warning(
            "Session summary failed query_id=%s stage=%s error_type=%s.",
            query_id,
            failure_stage,
            type(error).__name__,
        )
