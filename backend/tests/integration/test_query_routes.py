import asyncio
import json
from datetime import datetime, timezone
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import query
from app.schema.evaluation import AnswerEvaluation
from app.schema.retrieval import RAGQueryRequest, RAGQueryResponse, RetrievalSummary
from app.security.security import get_authenticated_query_user, get_authenticated_user
from app.service.query_management.errors import QueryLogPersistenceError, QuerySessionNotFoundError
from app.service.retrieval.errors import InvalidDocumentSelectionError, InvalidQueryError, RetrievalMethodError
from app.service.retrieval.query_progress import report_progress, report_tool_options


class QueryRoutesTests(TestCase):
    def setUp(self):
        self.session_id, self.query_id = UUID(int=1), UUID(int=2)
        self.identity = {"user_id": "owner", "role": "user", "email": "unknown"}
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        app = FastAPI()
        app.include_router(query.router)
        app.dependency_overrides[get_authenticated_user] = lambda: self.identity
        app.dependency_overrides[get_authenticated_query_user] = lambda: self.identity
        self.client = self.enterContext(TestClient(app))
        self.execute = self.enterContext(patch.object(query, "execute_query"))
        self.summarize = self.enterContext(patch.object(query, "store_completed_turn_summary"))
        self.question = {"query": "How large is the market?", "session_id": str(self.session_id)}

    def test_ready_answer_saves_summary_for_request_owner_and_session(self):
        self.execute.return_value = RAGQueryResponse(
            query_id=self.query_id,
            session_id=self.session_id,
            query=self.question["query"],
            answer="Demand grew.",
            answer_status="ready",
            evidence_status="sufficient",
            citations=[],
            retrieval_summary=RetrievalSummary(
                retrieval_methods=[], retrieved_evidence_count=0, cited_evidence_count=0,
            ),
        )
        response = self.client.post("/query", json=self.question)
        self.assertEqual(response.status_code, 200)
        self.summarize.assert_called_once_with(
            session_id=self.session_id,
            user_id="owner",
            query_id=self.query_id,
            query=self.question["query"],
            answer="Demand grew.",
        )

    def test_pending_or_failed_handoff_keeps_draft_private(self):
        for status, notification, http_status in (
            ("pending_human_review", "sent", 202),
            ("handoff_notification_failed", "failed", 503),
        ):
            with self.subTest(status=status):
                self.execute.return_value = RAGQueryResponse(
                    query_id=self.query_id, session_id=self.session_id, query=self.question["query"],
                    answer="Private draft", answer_status=status, evidence_status="insufficient",
                    citations=[], retrieval_summary=RetrievalSummary(
                        retrieval_methods=[], retrieved_evidence_count=0, cited_evidence_count=0,
                    ),
                    evaluation=AnswerEvaluation(
                        handoff_triggered=True, handoff_reason="Low confidence",
                        handoff_notification_status=notification,
                    ),
                )
                response = self.client.post("/query", json=self.question)
                self.assertEqual(response.status_code, http_status)
                self.assertIsNone(response.json()["answer"])
                self.assertNotIn("Private draft", response.text)
                self.assertEqual(response.json()["handoff_reason"], "Low confidence")
                self.assertEqual(response.json()["handoff_notification_status"], notification)
                self.assertIsNone(self.execute.call_args.args[2])
                streamed = self.client.post("/query/stream", json=self.question)
                self.assertEqual(streamed.status_code, 200)
                self.assertEqual(json.loads(streamed.text), {
                    "type": "result", "data": response.json(),
                })
                self.assertNotIn("Private draft", streamed.text)
        self.summarize.assert_not_called()

    def test_stream_delivers_progress_while_worker_is_running(self):
        release_worker = Event()

        def execute(*_args):
            report_progress("scope")
            report_tool_options(["public", "records"])
            if not release_worker.wait(timeout=5):
                raise RuntimeError("Progress did not arrive before the worker finished.")
            raise InvalidQueryError()

        self.execute.side_effect = execute

        async def read_events():
            response = await query.stream_query(
                RAGQueryRequest.model_validate(self.question), self.identity,
            )
            try:
                first = await asyncio.wait_for(anext(response.body_iterator), timeout=3)
                self.assertEqual(json.loads(first), {"type": "stage", "stage": "scope"})
                options = await asyncio.wait_for(anext(response.body_iterator), timeout=3)
                self.assertEqual(json.loads(options), {
                    "type": "tool_options", "options": ["public", "records"],
                })
            finally:
                release_worker.set()
            terminal = await asyncio.wait_for(anext(response.body_iterator), timeout=3)
            self.assertEqual(json.loads(terminal), {
                "type": "error", "message": InvalidQueryError().public_message,
            })
            with self.assertRaises(StopAsyncIteration):
                await anext(response.body_iterator)

        asyncio.run(read_events())
        self.execute.assert_called_once()

    def test_stream_saves_ready_summary_after_disconnect(self):
        release_worker = Event()
        summary_saved = Event()
        result = RAGQueryResponse(
            query_id=self.query_id, session_id=self.session_id, query=self.question["query"],
            answer="Demand grew.", answer_status="ready", evidence_status="sufficient",
            citations=[], retrieval_summary=RetrievalSummary(
                retrieval_methods=[], retrieved_evidence_count=0, cited_evidence_count=0,
            ),
        )

        def execute(*_args):
            report_progress("scope")
            if not release_worker.wait(timeout=5):
                raise RuntimeError("The stream did not close before the worker finished.")
            return result

        self.execute.side_effect = execute
        self.summarize.side_effect = lambda **_kwargs: summary_saved.set()

        async def disconnect():
            response = await query.stream_query(
                RAGQueryRequest.model_validate(self.question), self.identity,
            )
            try:
                first = await asyncio.wait_for(anext(response.body_iterator), timeout=3)
                self.assertEqual(json.loads(first), {"type": "stage", "stage": "scope"})
                await response.body_iterator.aclose()
                self.summarize.assert_not_called()
            finally:
                release_worker.set()
            self.assertTrue(await asyncio.to_thread(summary_saved.wait, 3))

        asyncio.run(disconnect())
        self.summarize.assert_called_once_with(
            session_id=self.session_id, user_id="owner", query_id=self.query_id,
            query=self.question["query"], answer="Demand grew.",
        )

    def test_query_failures_return_public_details(self):
        for error, status in (
            (InvalidQueryError(), 422),
            (InvalidDocumentSelectionError(), 422),
            (QuerySessionNotFoundError(), 404),
            (QueryLogPersistenceError("private diagnostic"), 502),
            (RetrievalMethodError("sql"), 502),
            (RuntimeError("private diagnostic"), 503),
        ):
            with self.subTest(error=type(error).__name__):
                self.execute.side_effect = error
                response = self.client.post("/query", json=self.question)
                self.assertEqual(response.status_code, status)
                self.assertNotIn("private diagnostic", response.text)
                if hasattr(error, "public_message"):
                    self.assertEqual(response.json(), {"detail": error.public_message})
        self.summarize.assert_not_called()

    def test_history_requires_session_for_anonymous_users(self):
        self.identity["role"] = "anonymous"
        with patch.object(query, "list_query_logs") as list_logs, patch.object(query, "get_query_log") as get_log:
            self.assertEqual(self.client.get("/queries").status_code, 422)
            self.assertEqual(self.client.get(f"/queries/{self.query_id}").status_code, 422)
            list_logs.assert_not_called()
            get_log.assert_not_called()

    def test_history_list_and_detail_apply_scope_and_redact_content(self):
        row = {
            "query_id": self.query_id, "session_id": self.session_id, "query": self.question["query"],
            "document_ids": [], "normalized_query": self.question["query"].lower(), "query_type": "semantic",
            "human_handoff": None, "answer": "Contact analyst@example.com.", "evidence_sufficient": True,
            "status": "completed", "error_stage": None,
            "created_at": datetime(2025, 1, 1, tzinfo=timezone.utc), "completed_at": None,
        }
        detail = {**row, "top_k": 5, "retrieval_methods": ["semantic"], "retrieval_plan": None, "sources": []}
        params = {"session_id": str(self.session_id)}
        with (
            patch.object(query, "list_query_logs", return_value=[row]) as list_logs,
            patch.object(query, "get_query_log", side_effect=[detail, None]) as get_log,
        ):
            listing = self.client.get("/queries", params={**params, "limit": 3, "offset": 1})
            self.assertEqual(listing.status_code, 200)
            self.assertEqual(listing.json()[0]["answer"], "Contact [redacted].")
            list_logs.assert_called_once_with(user_id="owner", session_id=self.session_id, limit=3, offset=1)
            path = f"/queries/{self.query_id}"
            response = self.client.get(path, params=params)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["answer"], "Contact [redacted].")
            get_log.assert_called_once_with(query_id=self.query_id, user_id="owner", session_id=self.session_id)
            self.identity["user_id"] = "different-user"
            self.assertEqual(self.client.get(path, params=params).status_code, 404)
            get_log.assert_called_with(query_id=self.query_id, user_id="different-user", session_id=self.session_id)

    def test_history_storage_errors_have_same_public_contract(self):
        failure = QueryLogPersistenceError("private diagnostic")
        with (
            patch.object(query, "list_query_logs", side_effect=failure),
            patch.object(query, "get_query_log", side_effect=failure),
        ):
            for path in ("/queries", f"/queries/{self.query_id}"):
                with self.subTest(path=path):
                    response = self.client.get(path)
                    self.assertEqual(response.status_code, 502)
                    self.assertEqual(response.json(), {"detail": failure.public_message})
