
import logging
import smtplib
import datetime
import secrets
import re
import html
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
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
from app.observability.tracing import observation
from app.service.plain_text import to_plain_text



logger = logging.getLogger(__name__)


def _plain_text_answer(value: Any) -> str:
    """Remove Markdown syntax before text is included in a handoff email."""
    return to_plain_text(value) or "Unavailable"


def _plain_text_email_html(answer: str) -> str:
    """Render plain text as escaped HTML paragraphs."""
    paragraphs = re.split(r"\n\s*\n", answer)
    rendered: list[str] = []
    for paragraph in paragraphs:
        lines = paragraph.splitlines()
        content = html.escape("\n".join(lines), quote=True).replace("\n", "<br>\n")
        if len(lines) == 1 and len(lines[0]) <= 100 and not re.search(r"[.!?]$", lines[0]):
            rendered.append(f"<h3>{content}</h3>")
        else:
            rendered.append(f"<p>{content}</p>")
    return "".join(rendered)

def generate_handoff_reference_id(now: Optional[datetime.datetime] = None) -> str:
    """Generate a unique handoff reference ID in format: HO-YYYYMMDD-HHMMSS-HEXCODE"""
    now = now or datetime.datetime.now(datetime.UTC)
    return f"HO-{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3).upper()}"


def evaluate_score(
    faithfulness: Optional[float],
    relevance: Optional[float],
    no_chunks: bool,
    confidence: Optional[float] = None,
    context_precision: Optional[float] = None,
    faithfulness_status: str = "scored",
    relevance_status: str = "scored",
    confidence_status: str = "scored",
    context_precision_status: str = "scored",
) -> Dict[str, Any]:
    """Escalate when answer grounding, relevance, confidence, or precision fails."""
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
        < max(0.0, CONTEXT_PRECISION_THRESHOLD - EVALUATION_THRESHOLD_TOLERANCE)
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
    fallback_reason = context.get("excerpt_fallback_reason")
    if fallback_reason:
        answer = (
            f"{_plain_text_answer(fallback_reason)} "
            "See Retrieved Evidence below for the source excerpts."
        )
    else:
        answer = _plain_text_answer(context.get("generated_answer"))

    before_answer = f"""HUMAN REVIEW REQUEST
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
"""
    after_answer = f"""
Faithfulness: {context['evaluation_scores']['faithfulness']}
Relevance: {context['evaluation_scores']['relevance']}
LLM judge confidence (uncalibrated): {context['evaluation_scores']['confidence']}
Faithfulness rationale: {_plain_text_answer(context['evaluation_rationales'].get('faithfulness') or 'Unavailable')}
Relevance rationale: {_plain_text_answer(context['evaluation_rationales'].get('relevance') or 'Unavailable')}
Confidence rationale: {_plain_text_answer(context['evaluation_rationales'].get('confidence') or 'Unavailable')}

RETRIEVED EVIDENCE
Included {context.get('included_chunk_count', 0)} of {context.get('retrieved_chunk_count', 0)} retrieved chunks; each excerpt is limited to 2,000 characters.
{_plain_text_answer(context['retrieved_chunks'])}

REQUEST PROCESSING FLOW
{processing_flow}
"""

    msg = MIMEMultipart("alternative")
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO
    msg["Subject"] = subject
    body = f"{before_answer}\nANSWER\n{answer}\n\nEVALUATION{after_answer}"
    msg.attach(MIMEText(body, "plain", "utf-8"))
    html_sections = (
        html.escape(before_answer, quote=True).replace("\n", "<br>\n")
        + "<h2>Answer</h2>"
        + _plain_text_email_html(answer)
        + "<h2>Evaluation</h2>"
        + html.escape(after_answer.lstrip("\n"), quote=True).replace("\n", "<br>\n")
    )
    html_body = (
        '<html><body style="font-family:Arial,sans-serif;color:#222;'
        'line-height:1.6;max-width:760px;margin:auto">'
        f"{html_sections}</body></html>"
    )
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    try:
        with observation(
            "human_handoff.email.send",
            as_type="tool",
            input={
                "reference_id": context.get("reference_id"),
                "query_id": context.get("query_id"),
                "priority": context.get("priority"),
            },
        ) as span:
            logger.info(
                "Sending human handoff email reference_id=%s query_id=%s.",
                context.get("reference_id"),
                context.get("query_id"),
            )
            try:
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                    server.starttls()
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                    server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
            except Exception as error:
                if span is not None:
                    span.update(
                        level="ERROR",
                        status_message=type(error).__name__,
                        output={"notification_status": "failed"},
                    )
                logger.exception(
                    "Failed to send human handoff email reference_id=%s.",
                    context.get("reference_id"),
                )
                return False
            if span is not None:
                span.update(output={"notification_status": "sent"})
            logger.info("Human handoff email sent successfully.")
            return True
    except Exception:
        logger.exception("Could not initialize human handoff email trace.")
        return False

