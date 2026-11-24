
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
    evaluation_threshold_tolerance as EVALUATION_THRESHOLD_TOLERANCE,
    smtp_host as SMTP_HOST,
    smtp_port as SMTP_PORT,
    smtp_username as SMTP_USERNAME,
    smtp_password as SMTP_PASSWORD,
    email_from as EMAIL_FROM,
    email_to as EMAIL_TO,
)
from app.observability.tracing import observation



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


def _inline_markdown_html(value: str) -> str:
    """Render common inline Markdown safely for the handoff email."""
    escaped = html.escape(value, quote=True)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2">\1</a>',
        escaped,
    )
    escaped = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", r"<strong>\1\2</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*|_(.+?)_", r"<em>\1\2</em>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped


def _markdown_email_html(value: Any) -> str:
    """Render the answer's common Markdown blocks as safe email HTML."""
    rendered: list[str] = []
    list_tag: str | None = None
    lines = str(value or "Unavailable").splitlines()
    index = 0

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            rendered.append(f"</{list_tag}>")
            list_tag = None

    while index < len(lines):
        line = lines[index].strip()
        if not line:
            close_list()
            index += 1
            continue
        fence = re.match(r"^```([^`]*)$", line)
        if fence:
            close_list()
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            rendered.append(
                '<pre style="white-space:pre-wrap;background:#f3f4f6;padding:12px;'
                'border-radius:6px;overflow-wrap:anywhere"><code>'
                + html.escape("\n".join(code_lines), quote=True)
                + "</code></pre>"
            )
            index += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        bullet = re.match(r"^[-*+]\s+(.+)$", line)
        numbered = re.match(r"^\d+[.)]\s+(.+)$", line)
        quote = re.match(r"^>\s?(.*)$", line)
        if re.match(r"^(?:Table Summary|Original Table):\s*$", line, re.IGNORECASE):
            close_list()
            rendered.append(
                '<p style="margin:12px 0 4px;color:#374151">'
                f"<strong>{_inline_markdown_html(line.rstrip(':'))}</strong></p>"
            )
            index += 1
            continue
        if line.startswith("|") and index + 1 < len(lines) and re.match(
            r"^\|?\s*:?-{3,}", lines[index + 1].strip()
        ):
            close_list()
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                row = lines[index].strip()
                if not re.match(r"^\|?\s*:?-{3,}", row):
                    rows.append([
                        cell.strip()
                        for cell in row.strip("|").split("|")
                    ])
                index += 1
            if rows:
                headers, *body_rows = rows
                rendered.append(
                    '<table style="border-collapse:collapse;width:100%;margin:12px 0">'
                    "<thead><tr>"
                )
                rendered.extend(
                    '<th style="text-align:left;background:#f3f4f6;padding:8px;'
                    f'border:1px solid #d1d5db">{_inline_markdown_html(cell)}</th>'
                    for cell in headers
                )
                rendered.append("</tr></thead><tbody>")
                for row in body_rows:
                    rendered.append("<tr>")
                    rendered.extend(
                        '<td style="vertical-align:top;padding:8px;'
                        f'border:1px solid #d1d5db">{_inline_markdown_html(cell)}</td>'
                        for cell in row
                    )
                    rendered.append("</tr>")
                rendered.append("</tbody></table>")
        elif heading:
            close_list()
            level = min(len(heading.group(1)) + 1, 4)
            rendered.append(
                f"<h{level}>{_inline_markdown_html(heading.group(2))}</h{level}>"
            )
            index += 1
        elif bullet or numbered:
            desired_tag = "ul" if bullet else "ol"
            if list_tag != desired_tag:
                if list_tag:
                    rendered.append(f"</{list_tag}>")
                rendered.append(f"<{desired_tag}>")
                list_tag = desired_tag
            content = (bullet or numbered).group(1)
            rendered.append(f"<li>{_inline_markdown_html(content)}</li>")
            index += 1
        elif quote:
            close_list()
            rendered.append(
                '<blockquote style="margin:10px 0;padding:8px 14px;'
                'border-left:3px solid #9ca3af;color:#4b5563">'
                f"{_inline_markdown_html(quote.group(1))}</blockquote>"
            )
            index += 1
        elif re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", line):
            close_list()
            rendered.append('<hr style="border:0;border-top:1px solid #d1d5db">')
            index += 1
        else:
            close_list()
            rendered.append(f"<p>{_inline_markdown_html(line)}</p>")
            index += 1
    close_list()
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
    faithfulness_status: str = "scored",
    relevance_status: str = "scored",
    confidence_status: str = "scored",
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
Confidence rationale: {context['evaluation_rationales'].get('confidence') or 'Unavailable'}

RETRIEVED EVIDENCE
Included {context.get('included_chunk_count', 0)} of {context.get('retrieved_chunk_count', 0)} retrieved chunks; each excerpt is limited to 2,000 characters.
{context['retrieved_chunks']}

REQUEST PROCESSING FLOW
{processing_flow}
"""

    msg = MIMEMultipart("alternative")
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))
    before_answer, _, answer_and_after = body.partition(
        "GENERATED ANSWER (PLAIN TEXT)\n"
    )
    _, answer_separator, after_answer = answer_and_after.partition(
        "\n\nEVALUATION\n"
    )
    if answer_separator:
        html_sections = (
            html.escape(before_answer, quote=True).replace("\n", "<br>\n")
            + "<h2>Answer</h2>"
            + _markdown_email_html(context.get("generated_answer"))
            + "<h2>Evaluation</h2>"
            + html.escape(after_answer, quote=True).replace("\n", "<br>\n")
        )
    else:
        html_sections = html.escape(body, quote=True).replace("\n", "<br>\n")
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

