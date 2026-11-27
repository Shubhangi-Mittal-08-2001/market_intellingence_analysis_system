import smtplib
from contextlib import nullcontext
from datetime import datetime, timezone
from email import policy
from email.parser import Parser
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from app.human_handoff import handoff_service as handoff


class HandoffScoreTests(TestCase):
    def test_threshold_tolerance_and_first_trigger_order(self):
        with patch.multiple(
            handoff, FAITHFULNESS_THRESHOLD=0.8, RELEVANCE_THRESHOLD=0.8,
            CONFIDENCE_THRESHOLD=0.8, EVALUATION_THRESHOLD_TOLERANCE=0.05,
        ):
            for faithfulness, relevance, confidence, missing_chunks, expected in (
                (0, 0, None, True, "retrieval returned no context"),
                (0, 0, None, False, "LLM judge confidence evaluation unavailable"),
                (0.74, 0.74, 0.74, False, "faithfulness below threshold"),
                (0.75, 0.74, 0.74, False, "answer relevance below threshold"),
                (0.75, 0.75, 0.74, False, "LLM judge confidence below threshold"),
                (0.75, 0.75, 0.75, False, "no escalation needed"),
            ):
                with self.subTest(expected=expected):
                    result = handoff.evaluate_score(faithfulness, relevance, missing_chunks, confidence)
                    self.assertEqual(result, {"trigger": expected != "no escalation needed", "reason": expected})

    def test_unavailable_and_partial_metrics_differ_from_not_applicable(self):
        for status in ("partial", "unavailable"):
            with self.subTest(status=status):
                self.assertEqual(
                    handoff.evaluate_score(1, 1, False, 1, faithfulness_status=status),
                    {"trigger": True, "reason": "faithfulness evaluation unavailable"},
                )
        self.assertFalse(handoff.evaluate_score(None, 1, False, 1, faithfulness_status="not_applicable")["trigger"])

    def test_reference_uses_supplied_timestamp_and_uppercase_suffix(self):
        with patch.object(handoff.secrets, "token_hex", return_value="a1b2cd") as token:
            self.assertEqual(
                handoff.generate_handoff_reference_id(datetime(2025, 2, 1, 14, 3, 5, tzinfo=timezone.utc)),
                "HO-20250201-140305-A1B2CD",
            )
        token.assert_called_once_with(3)


class HandoffEmailTests(TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            handoff, SMTP_HOST="smtp.example.test", SMTP_PORT=587, SMTP_USERNAME="fixture",
            SMTP_PASSWORD="fixture-password", EMAIL_FROM="app@example.test", EMAIL_TO="review@example.test",
        ))
        self.span = Mock()
        self.observe = self.enterContext(patch.object(handoff, "observation", return_value=nullcontext(self.span)))
        self.smtp = self.enterContext(patch.object(handoff.smtplib, "SMTP"))
        self.server = MagicMock()
        self.smtp.return_value.__enter__.return_value = self.server
        self.context = {
            "reference_id": "HO-fixture", "priority": "high", "trigger_reason": "Low confidence",
            "timestamp_india": "2025-02-01T14:00:00+05:30", "query_id": "query-1",
            "session_id": "session-1", "user_metadata": {"user_id": "owner"},
            "query": "Compare <retail> pricing", "generated_answer": "# Pricing\n\n**Prices** increased.\nReview <details>.",
            "evaluation_scores": {"faithfulness": 0.8, "relevance": None, "confidence": 0.2},
            "evaluation_statuses": {"confidence": "partial"},
            "evaluation_rationales": {"confidence": "**Limited sample**"},
            "retrieved_chunks": "Demand report", "retrieved_chunk_count": 2, "included_chunk_count": 1,
            "retrieval_methods": ["semantic", "sql"],
        }

    def test_message_has_plain_and_escaped_html_and_uses_tls(self):
        self.assertTrue(handoff.send_handoff_email(self.context))
        self.smtp.assert_called_once_with("smtp.example.test", 587, timeout=10)
        self.server.starttls.assert_called_once_with()
        self.server.login.assert_called_once_with("fixture", "fixture-password")
        sender, recipient, payload = self.server.sendmail.call_args.args
        self.assertEqual((sender, recipient), ("app@example.test", "review@example.test"))
        message = Parser(policy=policy.default).parsestr(payload)
        self.assertIn("HO-fixture", message["Subject"])
        self.assertEqual([part.get_content_type() for part in message.iter_parts()], ["text/plain", "text/html"])
        plain = message.get_body(preferencelist=("plain",)).get_content()
        html = message.get_body(preferencelist=("html",)).get_content()
        self.assertIn("Included 1 of 2", plain)
        self.assertIn("using semantic, sql", plain)
        self.assertIn("answer relevance: unavailable", plain)
        self.assertIn("judge confidence: partial", plain)
        self.assertIn("Confidence rationale: Limited sample", plain)
        self.assertIn("Confidence rationale: Limited sample", html)
        self.assertIn("Prices increased.", plain)
        self.assertIn("<h3>Pricing</h3>", html)
        self.assertIn("Review &lt;details&gt;.", html)
        self.assertIn("Compare &lt;retail&gt; pricing", html)
        self.span.update.assert_called_once_with(output={"notification_status": "sent"})

    def test_missing_confidence_explanation_is_explicit(self):
        self.context["evaluation_scores"]["confidence"] = None
        self.context["evaluation_rationales"] = {}
        self.assertTrue(handoff.send_handoff_email(self.context))
        message = Parser(policy=policy.default).parsestr(self.server.sendmail.call_args.args[2])
        plain = message.get_body(preferencelist=("plain",)).get_content()
        self.assertIn("LLM judge confidence (uncalibrated): Unavailable", plain)
        self.assertIn("Confidence rationale: No confidence rationale was recorded.", plain)

    def test_missing_smtp_configuration_stops_before_connection(self):
        with patch.object(handoff, "EMAIL_TO", ""):
            self.assertFalse(handoff.send_handoff_email(self.context))
        self.smtp.assert_not_called()

    def test_delivery_failure_and_trace_start_failure_return_false(self):
        self.server.sendmail.side_effect = smtplib.SMTPException("delivery failed")
        with self.assertLogs(handoff.logger, level="ERROR"):
            self.assertFalse(handoff.send_handoff_email(self.context))
            self.observe.side_effect = RuntimeError("trace start failed")
            self.assertFalse(handoff.send_handoff_email(self.context))
        self.smtp.assert_called_once()
        self.span.update.assert_called_once_with(
            level="ERROR", status_message="SMTPException", output={"notification_status": "failed"},
        )
