from datetime import date, datetime, timezone
from logging import NullHandler
from unittest import TestCase
from unittest.mock import patch
from uuid import UUID

from fastapi.testclient import TestClient

from app.routes import document, sessions
from app.security.security import get_authenticated_query_user, get_authenticated_user
from app.service.query_management.errors import QuerySessionPersistenceError

with patch("logging.FileHandler", return_value=NullHandler()), patch("logging.basicConfig"):
    import main


class ApplicationTests(TestCase):
    def setUp(self):
        self.identity = {"user_id": "analyst", "role": "user"}
        self.session_id = UUID("d7315e88-ad21-4159-85ba-030c38ccbafd")
        self.timestamp = datetime(2025, 2, 1, tzinfo=timezone.utc)
        self.enterContext(patch.dict(main.app.dependency_overrides, {
            get_authenticated_user: lambda: self.identity,
            get_authenticated_query_user: lambda: self.identity,
        }))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        self.export = self.enterContext(patch.object(main, "export_graph_diagrams"))
        self.warm_history = self.enterContext(patch.object(main, "initialize_query_history_storage"))
        self.warm_market = self.enterContext(patch.object(main, "initialize_market_query_engine"))
        self.flush = self.enterContext(patch.object(main, "flush_traces"))

    def test_health_request_is_served_after_a_dependency_warmup_failure(self):
        self.warm_history.side_effect = RuntimeError("database unavailable")
        with TestClient(main.app) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status": "ok"})
            self.export.assert_called_once_with()
            self.warm_history.assert_called_once_with()
            self.warm_market.assert_called_once_with()
            self.flush.assert_not_called()
        self.flush.assert_called_once_with()

    def test_openapi_exposes_all_application_endpoints(self):
        with TestClient(main.app) as client:
            response = client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            {path: set(operations) for path, operations in response.json()["paths"].items()},
            {
                "/health": {"get"},
                "/upload": {"post"},
                "/documents": {"get"},
                "/documents/{document_id}/content": {"get"},
                "/query": {"post"},
                "/query/stream": {"post"},
                "/queries": {"get"},
                "/queries/{query_id}": {"get"},
                "/queries/{query_id}/evaluation-review": {"get", "post"},
                "/evaluation/calibration": {"get"},
                "/evaluation/pending-reviews": {"get"},
                "/sessions": {"get", "post"},
            },
        )

    def test_session_creation_and_list_round_trip(self):
        stored = []

        def create(*, user_id):
            session = {"session_id": self.session_id, "created_at": self.timestamp}
            stored.append({**session, "user_id": user_id, "last_activity_at": self.timestamp})
            return session

        def list_sessions(*, user_id, limit, offset):
            visible = [row for row in stored if user_id is None or row["user_id"] == user_id]
            return visible[offset:offset + limit]

        with (
            patch.object(sessions, "create_query_session", side_effect=create) as persist,
            patch.object(sessions, "list_query_sessions", side_effect=list_sessions) as list_rows,
            TestClient(main.app) as client,
        ):
            response = client.post("/sessions")
            self.assertEqual(response.status_code, 201)
            self.assertEqual(response.json()["session_id"], str(self.session_id))
            persist.assert_called_once_with(user_id="analyst")

            response = client.get("/sessions", params={"limit": 1, "offset": 0})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()[0]["session_id"], str(self.session_id))
            self.assertEqual(response.json()[0]["user_id"], "analyst")
            list_rows.assert_called_once_with(user_id="analyst", limit=1, offset=0)
            self.assertEqual(client.get("/sessions", params={"offset": 1}).json(), [])

    def test_session_permissions_and_pagination_validate_before_storage(self):
        with patch.object(sessions, "list_query_sessions") as fetch, TestClient(main.app) as client:
            for params, status in (({"user_id": "other"}, 403), ({"limit": 0}, 422), ({"offset": -1}, 422)):
                with self.subTest(params=params):
                    self.assertEqual(client.get("/sessions", params=params).status_code, status)
            self.identity["role"] = "guest"
            self.assertEqual(client.get("/sessions").status_code, 403)
            fetch.assert_not_called()

    def test_admin_can_list_sessions_across_users_or_filter_by_owner(self):
        self.identity["role"] = "admin"
        with patch.object(sessions, "list_query_sessions", return_value=[]) as fetch, TestClient(main.app) as client:
            for params, owner in (({}, None), ({"user_id": "other"}, "other")):
                with self.subTest(params=params):
                    self.assertEqual(client.get("/sessions", params=params).json(), [])
                    fetch.assert_called_with(user_id=owner, limit=10, offset=0)

    def test_session_persistence_errors_return_public_message(self):
        error = QuerySessionPersistenceError("private database error")
        with (
            patch.object(sessions, "create_query_session", side_effect=error),
            patch.object(sessions, "list_query_sessions", side_effect=error),
            TestClient(main.app) as client,
        ):
            for method in (client.get, client.post):
                with self.subTest(method=method.__name__):
                    response = method("/sessions")
                    self.assertEqual(response.status_code, 502)
                    self.assertEqual(response.json(), {"detail": error.public_message})

    def test_document_list_applies_owner_filters_and_serializes_dates(self):
        row = {
            "document_id": self.session_id,
            "filename": "Market.pdf",
            "content_type": "application/pdf",
            "status": "processed",
            "active_status": True,
            "created_at": self.timestamp,
            "updated_at": self.timestamp,
            "size_bytes": 100,
            "chunks_created": 2,
            "content_types": {"text": 2},
            "image_captions_generated": 0,
            "embeddings_generated": 2,
        }
        params = {
            "status": "processed", "filename": "Market", "content_type": "application/pdf",
            "created_at_from": "01-02-2025", "created_at_to": "28-02-2025", "limit": 5, "offset": 1,
        }
        with patch.object(document, "list_user_documents", return_value=[row]) as fetch, TestClient(main.app) as client:
            response = client.get("/documents", params=params)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["created_at"], "01-02-2025")
        self.assertEqual(response.json()[0]["document_id"], str(self.session_id))
        fetch.assert_called_once_with(
            "analyst", status="processed", filename="Market", content_type="application/pdf",
            created_at_from=date(2025, 2, 1), created_at_to=date(2025, 2, 28), limit=5, offset=1,
        )

    def test_document_list_rejects_invalid_dates_before_storage(self):
        with patch.object(document, "list_user_documents") as fetch, TestClient(main.app) as client:
            for start, end in (
                ("2025-02-01", "28-02-2025"),
                ("1-02-2025", "28-02-2025"),
                ("28-02-2025", "01-02-2025"),
            ):
                with self.subTest(start=start, end=end):
                    response = client.get("/documents", params={"created_at_from": start, "created_at_to": end})
                    self.assertEqual(response.status_code, 422)
            fetch.assert_not_called()

    def test_document_content_is_owner_scoped_and_private(self):
        stored = {"filename": "Market report.pdf", "file_data": b"%PDF-test", "content_type": "application/pdf"}
        path = f"/documents/{self.session_id}/content"
        with patch.object(document, "get_user_document", side_effect=[stored, None]) as fetch, TestClient(main.app) as client:
            response = client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, stored["file_data"])
            self.assertEqual(response.headers["cache-control"], "private, no-store")
            self.assertEqual(response.headers["x-content-type-options"], "nosniff")
            self.assertIn("Market%20report.pdf", response.headers["content-disposition"])
            fetch.assert_called_once_with("analyst", str(self.session_id))
            self.identity["user_id"] = "another-analyst"
            self.assertEqual(client.get(path).status_code, 404)
            fetch.assert_called_with("another-analyst", str(self.session_id))
