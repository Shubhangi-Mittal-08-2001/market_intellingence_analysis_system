import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

from app.service.retrieval import session_summary


class SessionSummaryTests(TestCase):
    def setUp(self):
        self.turn = {
            "session_id": UUID(int=1), "query_id": UUID(int=2), "user_id": "owner",
            "query": "Market data for analyst@example.com", "answer": "Demand grew.",
        }
        self.prompt = Mock()
        self.prompt.compile.side_effect = lambda *, turn, **kwargs: [
            {"role": "system", "content": "Summarize the turn."},
            {"role": "user", "content": turn},
        ]
        self.client = Mock()
        self.client.get_prompt.return_value = self.prompt
        self.enterContext(patch.object(session_summary, "get_client", return_value=self.client))
        self.complete = self.enterContext(patch.object(session_summary, "chat_completion"))
        self.append = self.enterContext(
            patch.object(session_summary, "append_session_summary", return_value=True)
        )
        self.span = Mock()
        self.enterContext(
            patch.object(session_summary, "observation", side_effect=lambda *args, **kwargs: nullcontext(self.span))
        )

    def test_redacts_input_and_caps_normalized_output(self):
        content = " Contact   reviewer@example.com.\n" + "Market " * 90
        self.complete.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
        session_summary.store_completed_turn_summary(**self.turn)
        self.client.get_prompt.assert_called_once_with(name="SESSION_SUMMARY", type="chat", label="production")
        messages = self.complete.call_args.kwargs["messages"]
        self.assertEqual(json.loads(messages[1]["content"]), {
            "query": "Market data for [redacted]", "answer": "Demand grew.",
        })
        self.assertTrue(self.complete.call_args.kwargs["prefer_ollama"])
        stored = self.append.call_args.kwargs
        self.assertEqual({key: stored[key] for key in ("session_id", "query_id", "user_id")}, {
            key: self.turn[key] for key in ("session_id", "query_id", "user_id")
        })
        self.assertTrue(stored["summary"].startswith("Contact [redacted]. Market"))
        self.assertLessEqual(len(stored["summary"]), 500)
        self.assertNotIn("\n", stored["summary"])
        self.span.update.assert_called_once_with(output={"status": "persisted"})

    def test_empty_model_response_is_never_stored(self):
        for choices in ([], [SimpleNamespace(message=SimpleNamespace(content=" \n "))]):
            with self.subTest(choices=choices):
                self.complete.return_value = SimpleNamespace(choices=choices)
                session_summary.store_completed_turn_summary(**self.turn)
        self.append.assert_not_called()

    def test_accepts_the_production_query_and_answer_placeholders(self):
        self.prompt.compile.side_effect = lambda *, query, answer, **kwargs: [
            {"role": "system", "content": "Summarize the turn."},
            {"role": "user", "content": f"Question: {query}\nAnswer: {answer}"},
        ]
        self.complete.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Demand grew."))]
        )
        session_summary.store_completed_turn_summary(**self.turn)
        self.assertEqual(
            self.complete.call_args.kwargs["messages"][1]["content"],
            "Question: Market data for [redacted]\nAnswer: Demand grew.",
        )
        self.append.assert_called_once()

    def test_invalid_prompt_prevents_generation_and_storage(self):
        self.prompt.compile.side_effect = None
        self.prompt.compile.return_value = [
            {"role": "system", "content": "Summarize the turn."},
            {"role": "user", "content": "Unrelated content."},
        ]
        with self.assertLogs(session_summary.logger, level="WARNING") as captured:
            session_summary.store_completed_turn_summary(**self.turn)
        self.assertIn("stage=prompt_compile", captured.output[0])
        self.complete.assert_not_called()
        self.append.assert_not_called()

    def test_storage_failure_is_traced_without_interrupting_the_response(self):
        self.complete.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Demand grew."))]
        )
        self.append.side_effect = RuntimeError("storage failed")
        with self.assertLogs(session_summary.logger, level="WARNING") as captured:
            session_summary.store_completed_turn_summary(**self.turn)
        self.assertIn("stage=storage", captured.output[0])
        self.append.assert_called_once()
        self.span.update.assert_called_once_with(
            level="WARNING",
            output={"status": "failed", "stage": "storage", "error_type": "RuntimeError"},
        )
