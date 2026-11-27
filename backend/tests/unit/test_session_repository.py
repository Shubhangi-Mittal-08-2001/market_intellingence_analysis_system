import json
from contextlib import nullcontext
from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError

from app.service.query_management import session_repository as repository
from app.service.query_management import repository as query_repository
from app.service.query_management.errors import QuerySessionNotFoundError, QuerySessionPersistenceError


class SessionRepositoryTests(TestCase):
    def setUp(self):
        self.session_id = UUID(int=1)
        self.query_id = UUID(int=2)
        self.owner = {"session_id": self.session_id, "user_id": "owner"}
        self.engine = Mock(dialect=postgresql.dialect())
        self.connection = Mock()
        self.engine.begin.side_effect = lambda: nullcontext(self.connection)
        self.engine.connect.side_effect = lambda: nullcontext(self.connection)
        self.get_engine = self.enterContext(
            patch.object(repository, "get_document_engine", return_value=self.engine)
        )
        self.enterContext(patch.object(repository, "query_session_table_name", "query sessions"))
        self.enterContext(patch.object(repository, "query_session_memory_limit", 2))
        self.enterContext(patch.object(query_repository, "initialize_query_history_storage"))
        self.addCleanup(repository._ensure_session_table.cache_clear)
        repository.initialize_query_session_storage()
        self.connection.reset_mock()

    def test_initialization_uses_quoted_table_and_is_cached(self):
        repository._ensure_session_table.cache_clear()
        repository.initialize_query_session_storage()
        repository.initialize_query_session_storage()
        commands = [call.args[0] for call in self.connection.exec_driver_sql.call_args_list]
        self.assertEqual(len(commands), 4)
        self.assertIn('CREATE TABLE IF NOT EXISTS "query sessions"', commands[1])
        self.assertIn("ADD COLUMN IF NOT EXISTS context_summary", commands[2])
        self.assertIn('ON "query sessions" (user_id, created_at, session_id)', commands[3])

    def test_create_returns_database_timestamp_and_binds_owner(self):
        row = {"session_id": self.session_id, "created_at": datetime(2025, 1, 1, tzinfo=timezone.utc)}
        self.connection.execute.return_value.mappings.return_value.one.return_value = row
        with patch.object(repository, "uuid4", return_value=self.session_id):
            self.assertEqual(repository.create_query_session(user_id="owner"), row)
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn('INSERT INTO "query sessions"', str(statement))
        self.assertEqual(parameters, self.owner)

    def test_list_binds_pagination_and_optional_owner(self):
        self.connection.execute.return_value.mappings.return_value = [
            {"user_id": "owner", "question_preview": "Compare reports for owner@example.com"},
            {"user_id": "owner", "question_preview": None},
        ]
        for owner in ("owner", None):
            with self.subTest(owner=owner):
                self.assertEqual(repository.list_query_sessions(user_id=owner, limit=5, offset=2), [
                    {"user_id": "owner", "question_preview": "Compare reports for [redacted]"},
                    {"user_id": "owner", "question_preview": None},
                ])
                statement, parameters = self.connection.execute.call_args.args
                self.assertEqual("WHERE user_id = :user_id" in str(statement), owner is not None)
                self.assertIn("q.session_id = page.session_id AND q.user_id = page.user_id", str(statement))
                self.assertIn("ORDER BY q.created_at ASC, q.query_id ASC", str(statement))
                self.assertEqual(parameters, {"limit": 5, "offset": 2} | ({"user_id": owner} if owner else {}))

    def test_summary_reads_only_the_latest_turns(self):
        result = self.connection.execute.return_value
        result.scalar_one_or_none.return_value = [{"summary": item} for item in ("old", "previous", "latest")]
        self.assertEqual(repository.get_session_summary(**self.owner), "previous\nlatest")
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("session_id = :session_id AND user_id = :user_id", str(statement))
        self.assertEqual(parameters, self.owner)
        result.scalar_one_or_none.return_value = None
        self.assertEqual(repository.get_session_summary(**self.owner), "")

    def test_append_locks_the_owned_row_and_drops_old_turns(self):
        previous = [{"query_id": "old", "summary": "old"}, {"query_id": "last", "summary": "last"}]
        self.connection.execute.return_value.first.return_value = (previous.copy(),)
        repository.append_session_summary(**self.owner, query_id=self.query_id, summary="new")
        read, write = self.connection.execute.call_args_list
        self.assertIn("FOR UPDATE", str(read.args[0]))
        self.assertEqual(read.args[1], self.owner)
        self.assertEqual({key: write.args[1][key] for key in self.owner}, self.owner)
        self.assertEqual(json.loads(write.args[1]["summary"]), {
            "turns": [previous[-1], {"query_id": str(self.query_id), "summary": "new"}],
        })

    def test_append_ignores_missing_session_and_duplicate_turn(self):
        for row in (None, ([{"query_id": str(self.query_id), "summary": "existing"}],)):
            with self.subTest(row=row):
                self.connection.execute.reset_mock()
                self.connection.execute.return_value.first.return_value = row
                repository.append_session_summary(**self.owner, query_id=self.query_id, summary="new")
                self.connection.execute.assert_called_once()

    def test_touch_updates_only_the_owned_session(self):
        self.connection.execute.return_value.first.return_value = (self.session_id,)
        repository.touch_query_session(**self.owner)
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("SET last_activity_at = CURRENT_TIMESTAMP", str(statement))
        self.assertEqual(parameters, self.owner)
        self.connection.execute.return_value.first.return_value = None
        with self.assertRaises(QuerySessionNotFoundError):
            repository.touch_query_session(**self.owner)

    def test_storage_failures_are_mapped_to_public_repository_error(self):
        failure = SQLAlchemyError("database unavailable")
        self.connection.execute.side_effect = failure
        operations = {
            "read": lambda: repository.get_session_summary(**self.owner),
            "write": lambda: repository.append_session_summary(**self.owner, query_id=self.query_id, summary="new"),
            "create": lambda: repository.create_query_session(user_id="owner"),
            "list": lambda: repository.list_query_sessions(user_id="owner", limit=5, offset=0),
            "touch": lambda: repository.touch_query_session(**self.owner),
        }
        for name, operation in operations.items():
            with self.subTest(operation=name), self.assertRaises(QuerySessionPersistenceError) as raised:
                operation()
            self.assertIs(raised.exception.__cause__, failure)

    def test_initialization_failure_is_retryable(self):
        repository._ensure_session_table.cache_clear()
        self.connection.exec_driver_sql.side_effect = SQLAlchemyError("DDL failed")
        with self.assertRaises(QuerySessionPersistenceError):
            repository.initialize_query_session_storage()
        self.connection.exec_driver_sql.side_effect = None
        repository.initialize_query_session_storage()
        self.assertEqual(repository._ensure_session_table.cache_info().currsize, 1)

    def test_missing_database_configuration_is_mapped_to_repository_error(self):
        self.get_engine.side_effect = OSError("missing database settings")
        with self.assertRaises(QuerySessionPersistenceError):
            repository.initialize_query_session_storage()
