"""Generate and save summaries of completed session turns."""

import json
import logging
from uuid import UUID

from langfuse import get_client

from app.config.llm import chat_completion
from app.guardrails.query import redact_text
from app.observability.tracing import observation
from app.service.query_management.session_repository import append_session_summary

logger = logging.getLogger(__name__)


def store_completed_turn_summary(
    *, session_id: UUID, user_id: str, query_id: UUID, query: str, answer: str,
) -> None:
    """Generate and save one compact turn summary after sending the answer."""
    with observation(
        "query.session.summary.persist",
        input={"session_id": str(session_id), "query_id": str(query_id)},
    ) as span:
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
            safe_query = redact_text(query)
            safe_answer = redact_text(answer)
            turn = json.dumps({"query": safe_query, "answer": safe_answer}, ensure_ascii=False)
            messages = prompt.compile(turn=turn, query=safe_query, answer=safe_answer)
            if (
                len(messages) != 2
                or messages[0].get("role") != "system"
                or not isinstance(messages[0].get("content"), str)
                or not messages[0]["content"].strip()
                or messages[1].get("role") != "user"
                or not isinstance(messages[1].get("content"), str)
            ):
                raise ValueError("Session summary prompt must contain system and user messages.")
            user_content = messages[1]["content"]
            if user_content != turn and not (
                safe_query and safe_answer and safe_query in user_content and safe_answer in user_content
            ):
                raise ValueError("Session summary prompt must include the query and answer.")

            failure_stage = "generation"
            response = chat_completion(
                "query.session.summarize",
                prefer_ollama=True,
                messages=messages,
            )
            content = response.choices[0].message.content if response.choices else None
            summary = redact_text(" ".join((content or "").split()))[:500].strip()
            if not summary:
                raise ValueError("Session summary generation returned empty text.")
            failure_stage = "storage"
            if not append_session_summary(
                session_id=session_id, user_id=user_id, query_id=query_id, summary=summary,
            ):
                raise ValueError("The owned conversation no longer exists.")
            if span is not None:
                span.update(output={"status": "persisted"})
            logger.info("Session summary persisted query_id=%s session_id=%s.", query_id, session_id)
        except Exception as error:
            if span is not None:
                span.update(
                    level="WARNING",
                    output={"status": "failed", "stage": failure_stage, "error_type": type(error).__name__},
                )
            logger.warning(
                "Session summary failed query_id=%s stage=%s error_type=%s.",
                query_id,
                failure_stage,
                type(error).__name__,
            )
