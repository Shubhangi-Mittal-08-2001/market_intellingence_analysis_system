"""Apply privacy checks to schema-validated query responses."""

from pydantic import BaseModel, ValidationError

from app.guardrails.query import QueryGuardrailError, redact_payload


def guard_response[ResponseModel: BaseModel](response: ResponseModel) -> ResponseModel:
    """Return a redacted response that still conforms to its declared schema."""
    try:
        payload = redact_payload(response.model_dump(mode="json"), redact_keys=True)
        answer = payload.get("answer")
        if isinstance(answer, str) and not answer.strip():
            raise ValueError("Empty answer")
        return type(response).model_validate(payload)
    except (ValidationError, ValueError, TypeError):
        raise QueryGuardrailError(
            "We couldn't prepare a safe response. Please try rephrasing your question.",
            502,
        ) from None
