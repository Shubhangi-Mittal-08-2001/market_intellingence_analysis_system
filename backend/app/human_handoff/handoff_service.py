
import logging
import smtplib
import datetime
import secrets
import re
from email.mime.text import MIMEText
from typing import Dict, Any, Optional
from app.config.settings import (
    faithfulness_threshold as FAITHFULNESS_THRESHOLD,
    relevance_threshold as RELEVANCE_THRESHOLD,
    confidence_threshold as CONFIDENCE_THRESHOLD,
    context_precision_threshold as CONTEXT_PRECISION_THRESHOLD,
    evaluation_threshold_tolerance as EVALUATION_THRESHOLD_TOLERANCE,
    smtp_host as SMTP_HOST,
    smtp_port as SMTP_PORT,
    smtp_username as SMTP_USERNAME,
    smtp_password as SMTP_PASSWORD,
    email_from as EMAIL_FROM,
    email_to as EMAIL_TO,
)



logger = logging.getLogger(__name__)


def _plain_text_answer(value: Any) -> str:
    """Remove Markdown presentation syntax before an answer enters an email."""
    lines = []
    for raw_line in str(value or "Unavailable").splitlines():
        line = raw_line.strip()
        if not line:
            lines.append("")
            continue
        if re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^\s*[-*+]\s+", "• ", line)
        line = re.sub(r"^\s*\d+[.)]\s+", "• ", line)
        line = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", line)
        line = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), line)
        line = re.sub(r"\*(.+?)\*|_(.+?)_", lambda m: m.group(1) or m.group(2), line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        if line.startswith("|") and line.endswith("|"):
            line = " · ".join(cell.strip() for cell in line[1:-1].split("|"))
        lines.append(line)
    return "\n".join(lines).strip() or "Unavailable"


def generate_handoff_reference_id(now: Optional[datetime.datetime] = None) -> str:
    """Generate a unique handoff reference ID in format: HO-YYYYMMDD-HHMMSS-HEXCODE"""
    now = now or datetime.datetime.now(datetime.UTC)
    return f"HO-{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3).upper()}"


def evaluate_score(
    faithfulness: Optional[float],
    relevance: Optional[float],
    no_chunks: bool,
    confidence: Optional[float] = None,
    faithfulness_status: str = "scored",
    relevance_status: str = "scored",
    confidence_status: str = "scored",
    context_precision_status: str = "not_applicable",
    context_precision: Optional[float] = None,
) -> Dict[str, Any]:
    """Determines if the system should escalate based on evaluation scores."""
    # Check triggers in order and return {"trigger": bool, "reason": str}:
    # 1. no_chunks → "retrieval returned no context"
    if no_chunks:
        return {"trigger": True, "reason": "retrieval returned no context"}
    for metric, value, metric_status in (
        ("faithfulness", faithfulness, faithfulness_status),
        ("answer relevance", relevance, relevance_status),
        ("LLM judge confidence", confidence, confidence_status),
        ("context precision", context_precision, context_precision_status),
    ):
        if metric_status in {"unavailable", "partial"} or (
            value is None and metric_status != "not_applicable"
        ):
            return {
                "trigger": True,
                "reason": f"{metric} evaluation unavailable",
            }
    if (
        faithfulness is not None
        and faithfulness
        < max(0.0, FAITHFULNESS_THRESHOLD - EVALUATION_THRESHOLD_TOLERANCE)
    ):
        return {"trigger": True, "reason": "faithfulness below threshold"}
    if (
        relevance is not None
        and relevance
        < max(0.0, RELEVANCE_THRESHOLD - EVALUATION_THRESHOLD_TOLERANCE)
    ):
        return {"trigger": True, "reason": "answer relevance below threshold"}
    if (
        confidence is not None
        and confidence
        < max(0.0, CONFIDENCE_THRESHOLD - EVALUATION_THRESHOLD_TOLERANCE)
    ):
        return {"trigger": True, "reason": "LLM judge confidence below threshold"}
    if (
        context_precision is not None
        and context_precision
        < max(
            0.0,
            CONTEXT_PRECISION_THRESHOLD - EVALUATION_THRESHOLD_TOLERANCE,
        )
    ):
        return {"trigger": True, "reason": "context precision below threshold"}
    return {"trigger": False, "reason": "no escalation needed"}


def _format_processing_flow(context: Dict[str, Any]) -> str:
    """Build a useful request timeline from the handoff context."""
    lines = ["1. Query received."]

    retrieved_count = context.get("retrieved_chunk_count")
    retrieval_methods = context.get("retrieval_methods")
    if isinstance(retrieved_count, int):
        retrieval_detail = f"{retrieved_count} evidence chunks retrieved"
        if isinstance(retrieval_methods, list) and retrieval_methods:
            retrieval_detail += (
                " using " + ", ".join(str(method) for method in retrieval_methods)
            )
        lines.append(f"2. Retrieval completed: {retrieval_detail}.")

    scores = context.get("evaluation_scores")
    statuses = context.get("evaluation_statuses")
    if isinstance(scores, dict):
        statuses = statuses if isinstance(statuses, dict) else {}
        evaluation_details = []
        for key, label in (
            ("faithfulness", "faithfulness"),
            ("relevance", "answer relevance"),
            ("confidence", "judge confidence"),
        ):
            status = statuses.get(key)
            if not isinstance(status, str):
                status = "scored" if scores.get(key) is not None else "unavailable"
            evaluation_details.append(f"{label}: {status}")
        lines.append(
            "3. Answer generated and evaluation completed "
            f"({'; '.join(evaluation_details)})."
        )
    else:
        lines.append("3. Answer generated.")

    reason = context.get("trigger_reason")
    if isinstance(reason, str) and reason.strip():
        step = len(lines) + 1
        lines.append(
            f"{step}. Human handoff triggered: {reason.strip()}."
        )

    return "\n".join(lines)


def send_handoff_email(context: Dict[str, Any]) -> bool:
    """Send a UTF-8 handoff email and report whether SMTP accepted it.

    Required variables: SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD,
    APPLICATION_EMAIL, and SUPPORT_EMAIL.
    """
    smtp_config = {
        "SMTP_HOST": SMTP_HOST,
        "SMTP_USERNAME": SMTP_USERNAME,
        "SMTP_PASSWORD": SMTP_PASSWORD,
        "APPLICATION_EMAIL": EMAIL_FROM,
        "SUPPORT_EMAIL": EMAIL_TO,
    }
    missing_config = [name for name, value in smtp_config.items() if not value]
    if missing_config:
        logger.warning(
            "SMTP configuration is incomplete; missing %s. Cannot send handoff email.",
            ", ".join(missing_config),
        )
        return False
    # Keep the subject ASCII-safe and encode the body as UTF-8.
    subject = (
        "[HUMAN HANDOFF] Ref "
        + str(context.get("reference_id"))
        + " - "
        + str(context.get("trigger_reason"))
    )
    processing_flow = _format_processing_flow(context)
    # Plain-text handoff email template: context first, answer and evidence next,
    # operational diagnostics last for quick review.
    body = f"""HUMAN REVIEW REQUEST
Reference: {context['reference_id']}
Priority: {context['priority']}
Reason: {context['trigger_reason']}
Timestamp (India Standard Time): {context['timestamp_india']}

REQUEST DETAILS
Query ID: {context.get('query_id', 'Unavailable')}
Trace ID: {context.get('langfuse_trace_id') or 'Unavailable'}
Request ID: {context.get('request_id') or 'Unavailable'}
Session ID: {context['session_id']}
User email: {context['user_metadata'].get('email') or 'Unavailable'}
User ID: {context['user_metadata'].get('user_id') or 'Unavailable'}

USER QUESTION
{context['query']}

GENERATED ANSWER (PLAIN TEXT)
{_plain_text_answer(context.get('generated_answer'))}

EVALUATION
Faithfulness: {context['evaluation_scores']['faithfulness']}
Relevance: {context['evaluation_scores']['relevance']}
LLM judge confidence (uncalibrated): {context['evaluation_scores']['confidence']}
Faithfulness rationale: {context['evaluation_rationales'].get('faithfulness') or 'Unavailable'}
Relevance rationale: {context['evaluation_rationales'].get('relevance') or 'Unavailable'}
Context precision rationale: {context['evaluation_rationales'].get('context_precision') or 'Unavailable'}
Confidence rationale: {context['evaluation_rationales'].get('confidence') or 'Unavailable'}

RETRIEVED EVIDENCE
Included {context.get('included_chunk_count', 0)} of {context.get('retrieved_chunk_count', 0)} retrieved chunks; each excerpt is limited to 2,000 characters.
{context['retrieved_chunks']}

REQUEST PROCESSING FLOW
{processing_flow}
"""

    msg = MIMEText(body, "plain", "utf-8")
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO
    msg["Subject"] = subject

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
            server.starttls()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        logger.info("Human handoff email sent successfully.")
        return True
    except Exception as e:
        logger.error(f"Failed to send handoff email: {e}")
        return False

