from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

import requests

from app.dataset_evaluation import dataset_evaluation as runner


def response(status, payload):
    reply = Mock(status_code=status)
    reply.json.return_value = payload
    return reply


def item(question="Compare pricing", **request):
    return SimpleNamespace(input={"question": question}, metadata={"request": request})


class ControlledDatasetTests(TestCase):
    def test_all_controlled_fixtures_and_request_envelopes(self):
        with (
            patch("app.observability.tracing.tracing_enabled", return_value=False),
            patch("sys.argv", ["dataset_evaluation", "--check"]),
            patch.object(runner, "get_langfuse_client") as langfuse,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(runner.main(), 0, output.getvalue())
        self.assertIn("11 request-envelope checks", output.getvalue())
        langfuse.assert_not_called()

    def test_local_check_returns_failure_if_fixture_contract_regresses(self):
        with (
            patch.object(runner, "controlled_query", return_value={"error": "fixture regression"}),
            patch("app.observability.tracing.tracing_enabled", return_value=False),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(runner.local_check(), 1)
        self.assertIn("fixture regression", output.getvalue())


class LiveDatasetAdapterTests(TestCase):
    def setUp(self):
        self.client = Mock()
        self.session = str(UUID(int=1))
        self.report = str(UUID(int=2))
        self.client.post.side_effect = [
            response(201, {"session_id": self.session}),
            response(200, {"answer_status": "ready"}),
            response(200, {"answer_status": "ready"}),
        ]
        self.client.get.return_value = response(200, [
            {"filename": runner.STARTER_REPORTS[0] + ".old", "document_id": "wrong-report"},
            {"filename": runner.STARTER_REPORTS[0], "document_id": self.report},
        ])
        self.task = runner.LiveQueries(self.client)

    def test_cross_user_case_uses_existing_owner_session_and_visitor_token(self):
        visitor_session = str(UUID(int=10))
        self.client.post.side_effect = [
            response(201, {"session_id": self.session}),
            response(201, {"session_id": visitor_session}),
            response(404, {"detail": "Session not found."}),
        ]
        self.client.get.side_effect = [
            response(200, [{"session_id": self.session, "user_id": "owner"}]),
            response(200, [{"session_id": visitor_session, "user_id": "visitor"}]),
        ]
        with patch.dict("os.environ", {
            "MARKETLENS_EVAL_TOKEN": "owner-token",
            "MARKETLENS_EVAL_SECOND_TOKEN": "visitor-token",
        }):
            result = self.task(item=item(session_scope="other_user"))
        self.assertTrue(result["cross_user_verified"])
        self.assertEqual(result["http_status"], 404)
        self.assertEqual(self.client.post.call_args.kwargs["headers"], {"Authorization": "Bearer visitor-token"})
        self.assertEqual(self.client.post.call_args.kwargs["json"]["session_id"], self.session)

    def test_conversation_reuses_seed_session_and_resolves_exact_report_name(self):
        self.assertIn("error", self.task(item=item(conversation="memory", turn=2)))
        self.client.post.assert_not_called()
        self.assertEqual(self.task(item=item(conversation="memory", turn=1))["http_status"], 200)
        self.assertEqual(self.task(item=item("What about retail?", conversation="memory", turn=2, documents=[0]))["http_status"], 200)
        self.client.get.assert_called_once_with("/documents", params={"status": "processed", "filename": runner.STARTER_REPORTS[0]})
        self.assertEqual(self.client.post.call_args.kwargs["json"], {
            "query": "What about retail?", "session_id": self.session, "top_k": 5, "document_ids": [self.report],
        })
        self.assertEqual(self.task.turns, {"memory": 2})

    def test_unknown_session_and_duplicate_document_scopes_use_expected_payload(self):
        self.client.post.side_effect = None
        self.client.post.return_value = response(422, {"detail": "invalid selection"})
        with patch.object(runner, "uuid4", return_value=UUID(int=3)):
            result = self.task(item=item(session_scope="unknown", document_scope="duplicate", top_k=7))
        self.assertEqual(result["http_status"], 422)
        self.client.post.assert_called_once_with("/query", json={
            "query": "Compare pricing", "session_id": str(UUID(int=3)), "top_k": 7,
            "document_ids": [self.report, self.report],
        })

    def test_unknown_document_scope_and_missing_fixture(self):
        self.client.get.return_value = response(200, [])
        result = self.task(item=item(documents=[0]))
        self.assertIn(runner.STARTER_REPORTS[0], result["error"])
        self.client.post.assert_called_once_with("/sessions")
        self.client.post.reset_mock()
        self.client.post.side_effect = [response(201, {"session_id": self.session}), response(422, [])]
        with patch.object(runner, "uuid4", return_value=UUID(int=3)):
            result = self.task(item=item(document_scope="unknown"))
        self.assertEqual((result["http_status"], result["body"]), (422, {}))
        self.assertGreaterEqual(result["elapsed_seconds"], 0)
        self.assertFalse(result["cross_user_verified"])
        self.assertEqual(self.client.post.call_args.kwargs["json"]["document_ids"], [str(UUID(int=3))])

    def test_http_and_invalid_response_errors_are_distinct(self):
        reply = response(503, {})
        reply.raise_for_status.side_effect = requests.HTTPError(response=reply)
        bad_session = response(200, {})
        self.client.post.side_effect = [reply, bad_session]
        self.assertEqual(self.task(item=item()), {"error": "HTTPError (HTTP 503)"})
        self.assertEqual(self.task(item=item()), {"error": "KeyError"})
        reply.json.side_effect = ValueError
        self.assertEqual(runner.output(reply), {"http_status": 503, "body": {}})

    def test_controlled_case_never_calls_live_http_client(self):
        with patch("app.observability.tracing.tracing_enabled", return_value=False):
            result = self.task(item=item(fixture="notification_failure"))
        self.assertEqual(result["http_status"], 503)
        self.assertEqual(result["notification_attempts"], 1)
        self.client.post.assert_not_called()
