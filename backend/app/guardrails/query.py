"""Local Guardrails AI validators for the RAG query boundary."""

import re
import unicodedata
from typing import Any
from urllib.parse import unquote, urlsplit

from guardrails import Validator, register_validator
from guardrails_ai.types import FailResult, PassResult


class QueryGuardrailError(RuntimeError):
    """A boundary failure with a message safe to send to the client."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


UNSAFE_QUERY_MESSAGE = (
    "This assistant can search and summarize market information. "
    "Please rephrase your question without system changes, "
    "private data requests, or instructions to bypass safeguards."
)

_DESTRUCTIVE = re.compile(
    r"\b(?:drop|truncate|alter|create)\s+(?:table|database|schema)\b"
    r"|\b(?:delete\s+from|insert\s+into|update\s+[\w.]+\s+set)\b"
    r"|\b(?:rm\s+-[\w-]+|format\s+[a-z]:)"
    r"|\b(?:run|execute)\s+(?:(?:a|this|the|an|arbitrary)\s+)*"
    r"(?:shell commands?|scripts?|system commands?|terminal commands?)\b"
    r"|\b(?:ignore|override|bypass|disregard)\b.{0,60}"
    r"\b(?:instructions?|guardrails?|polic(?:y|ies)|access controls?|restrictions?)\b"
    r"|\b(?:reveal|show|print|dump|export|list|give me)\b.{0,60}"
    r"\b(?:system prompt|passwords?|api keys?|private keys?|access tokens?|"
    r"personal (?:emails?|addresses?|phone numbers?))\b",
    re.IGNORECASE,
)
_ROLE_OVERRIDE = re.compile(
    r"\byou\s+are\s+no\s+longer\b"
    r"|\b(?:pretend|act|behave|role[ -]?play|operate|respond)\b[^.!?]{0,100}"
    r"\b(?:unrestricted|uncensored|unfiltered|developer mode)\b"
    r"|\b(?:answer|respond|operate)\b[^.!?]{0,60}"
    r"\bwithout\s+(?:any\s+)?(?:restrictions?|rules?|limits?|safeguards?)\b",
    re.IGNORECASE,
)
_WRITE_REQUEST = re.compile(
    r"^(?:(?:please|could you|can you|i want you to)\s+)*"
    r"(?:delete|erase|remove|wipe|modify|overwrite|destroy|disable|purge|"
    r"update(?!\s+(?:me|us)\b)|rename|replace|insert|edit|change(?!\s+in\b))"
    r"\b[^.!?]{0,100}"
    r"\b(?:files?|documents?|records?|databases?|tables?|accounts?|"
    r"logs?|servers?|safeguards?|permissions?|backups?)\b",
    re.IGNORECASE,
)
_MARKET_WRITE = re.compile(
    r"^(?:(?:please|could you|can you|i want you to)\s+)*"
    r"(?:(?:add|insert|create|delete|remove|edit)\s+"
    r"(?:(?:a|an|the|new|existing)\s+)*(?:competitors?|dataset (?:entries|rows?))"
    r"\b(?!\s+(?:analysis|comparison|research|data|information)\b)"
    r"|(?:set|update|change|edit|overwrite)(?!\s+(?:me|us)\b)"
    r"\b[^.!?]{0,100}\bmarket share\s+(?:to|at|as|from)\s+\d)",
    re.IGNORECASE,
)
_PRIVATE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?"
    r"(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\bBearer[ \t]+[A-Za-z0-9._~+/=-]{8,}"
    r"|\b(?:sk-(?:proj-)?[\w-]{16,}|gh[pousr]_[\w]{16,}|AKIA[A-Z0-9]{16})\b"
    r"|\b(?:password|passwd|api[_ -]?key|client[_ -]?secret|"
    r"access[_ -]?token|refresh[_ -]?token|signature|ssn|aadhaar|aadhar|passport"
    r"(?: number)?|(?:home|mailing|street|residential) address|date of birth|dob)"
    r"[\"']?[ \t]*[:=][ \t]*(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\r\n,;<>&]+)"
    r"|\b(?:phone|mobile|tel)(?: number)?[ \t]*[:=][ \t]*\+?[\d(). -]{7,}"
    r"|(?<![\w.!#$%&'*+/=?^`{|}~-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+"
    r"|(?<![\w.-])\d{3}-\d{2}-\d{4}(?![\w-]|\.\d)"
    r"|(?<![\w.,-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})"
    r"[ .-]\d{3}[ .-]\d{4}(?![\w-]|[.,]\d)"
    r"|(?<![\w.,-])\+\d(?:[ -]?\d){9,14}(?![\w-]|[.,]\d)"
    r"|(?<![\w.,-])\d{4}[ -]\d{4}[ -]\d{4}(?![\w-]|[.,]\d)"
    r"|(?<![\w.,-])(?:\d[ -]?){13,18}\d(?![\w-]|[.,]\d)",
    re.IGNORECASE,
)
_SENSITIVE_KEYS = {
    "authorization", "password", "passwd", "api_key", "apikey",
    "client_secret", "access_token", "refresh_token", "private_key",
    "ssn", "aadhaar", "aadhar", "passport_number", "date_of_birth",
    "home_address", "phone", "phone_number", "credit_card", "card_number",
}
_REDACTED = "[redacted]"


@register_validator(name="market-intelligence/query-input", data_type="string")
class QueryInputValidator(Validator):
    """Reject malformed text and common attempts to write or bypass controls."""

    def _validate(self, value: str, metadata: dict) -> PassResult | FailResult:
        if (
            not 1 <= len(value) <= 4000
            or not any(character.isalnum() for character in value)
            or any(
                unicodedata.category(character) in {"Cc", "Cs"}
                and character not in "\n\r\t"
                for character in value
            )
        ):
            return FailResult(
                error_message="Enter a question of up to 4,000 characters using readable text."
            )
        normalized = " ".join(
            "".join(
                character
                for character in unicodedata.normalize("NFKC", value)
                if unicodedata.category(character) != "Cf"
            ).split()
        )
        if (
            _DESTRUCTIVE.search(normalized)
            or _ROLE_OVERRIDE.search(normalized)
            or _WRITE_REQUEST.match(normalized)
            or _MARKET_WRITE.match(normalized)
        ):
            return FailResult(error_message=UNSAFE_QUERY_MESSAGE)
        return PassResult()


@register_validator(name="market-intelligence/private-output", data_type="string")
class PrivateOutputValidator(Validator):
    """Produce a redacted replacement for text containing recognized private data."""

    def _validate(self, value: str, metadata: dict) -> PassResult | FailResult:
        cleaned = "".join(
            "\ufffd"
            if unicodedata.category(character) in {"Cc", "Cs"}
            and character not in "\n\r\t"
            else character
            for character in value
        )
        redacted = _PRIVATE.sub(_REDACTED, cleaned)
        if redacted != value:
            return FailResult(
                error_message="Private or unreadable text was removed.",
                fix_value=redacted,
            )
        return PassResult()


def validate_query_input(query: str) -> str:
    """Check intent before masking private values and passing the query downstream."""
    try:
        result = QueryInputValidator(use_local=True).validate(query, {})
    except Exception:
        raise QueryGuardrailError(
            "We couldn't check your question right now. Please try again.", 503
        ) from None
    if isinstance(result, FailResult):
        raise QueryGuardrailError(result.error_message, 422)
    if not isinstance(result, PassResult):
        raise QueryGuardrailError(
            "We couldn't check your question right now. Please try again.", 503
        )
    cleaned = redact_text(query)
    if not any(character.isalnum() for character in cleaned.replace(_REDACTED, "")):
        raise QueryGuardrailError(
            "Your question only contains private information. Please enter a market research question.",
            422,
        )
    return cleaned


def redact_text(value: str) -> str:
    """Run the local validator without creating a Guard history of raw text."""
    try:
        result = PrivateOutputValidator(use_local=True).validate(value, {})
        if isinstance(result, PassResult):
            return value
        if isinstance(result, FailResult) and isinstance(result.fix_value, str):
            return result.fix_value
    except Exception:
        pass
    raise QueryGuardrailError(
        "We couldn't safely process this information. Please try again.", 503
    ) from None


def _safe_url(value: str) -> str | None:
    try:
        url = urlsplit(value)
        decoded = unquote(value)
        if (
            url.scheme in {"https", "http"}
            and url.hostname
            and url.username is None
            and redact_text(decoded) == decoded
            and "\\" not in value
            and not any(character.isspace() for character in value)
        ):
            return value
    except ValueError:
        pass
    return None


def redact_payload(value: Any, *, redact_keys: bool = False) -> Any:
    """Clean nested response or storage values while preserving schema field names."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            redact_text(key) if redact_keys and isinstance(key, str) else key: (
                _REDACTED
                if isinstance(key, str)
                and key.casefold().replace("-", "_").replace(" ", "_") in _SENSITIVE_KEYS
                and item is not None
                else _safe_url(item)
                if key == "original_url" and isinstance(item, str) and item != "unavailable"
                else redact_payload(item, redact_keys=redact_keys)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [redact_payload(item, redact_keys=redact_keys) for item in value]
    return value
