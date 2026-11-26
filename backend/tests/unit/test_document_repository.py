import json
from datetime import date
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from sqlalchemy.dialects import postgresql

from app.schema.llm_usage import LLMAttempt
from app.service.document_management import repository


class DocumentRepositoryTests(TestCase):
    def setUp(self):
        self.connection = Mock(dialect=postgresql.dialect())
        self.engine = MagicMock()
        for operation in (self.engine.begin, self.engine.connect):
            operation.return_value.__enter__.return_value = self.connection
        self.enterContext(patch.object(repository, "_get_engine", return_value=self.engine))
        self.inspector = Mock()
        self.inspector.get_unique_constraints.return_value = []
        self.enterContext(patch.object(repository, "inspect", return_value=self.inspector))
        self.upload = {
            "document_id": "new", "user_id": "owner", "content_hash": "same-content",
            "filename": "Market.pdf", "content_type": "application/pdf", "file_data": b"fixture",
        }

    def result(self, *, rowcount=1, row=None, rows=None):
        result = Mock(rowcount=rowcount)
        if rows is None:
            result.mappings.return_value.one.return_value = row
            result.mappings.return_value.first.return_value = row
        else:
            result.mappings.return_value = rows
        return result

    def test_first_reservation_and_active_duplicate(self):
        for inserted, status in ((True, "processing"), (False, "processing"), (False, "processed")):
            with self.subTest(inserted=inserted, status=status):
                self.connection.execute.reset_mock()
                row = {"document_id": "new" if inserted else "existing", "status": status, "content_types": '{"text": 2}'}
                self.connection.execute.side_effect = [self.result(rowcount=int(inserted)), self.result(row=row)]
                reserved, retry, document, previous = repository.reserve_document(**self.upload)
                self.assertEqual((reserved, retry, previous), (inserted, False, []))
                self.assertEqual(document, {**row, "content_types": {"text": 2}})
                insert, read = self.connection.execute.call_args_list
                self.assertEqual(insert.args[1], {**self.upload, "size_bytes": len(self.upload["file_data"])})
                self.assertIn("ON CONFLICT (user_id, content_hash)", str(insert.args[0]))
                self.assertIn("FOR UPDATE", str(read.args[0]))
                self.assertEqual(read.args[1], {"user_id": "owner", "content_hash": "same-content"})

    def test_failed_upload_retry_archives_old_version_and_returns_history(self):
        self.connection.execute.side_effect = [
            self.result(rowcount=0),
            self.result(row={"document_id": "old", "status": "failed"}),
            self.result(rows=[{"document_id": "older"}, {"document_id": "old"}]),
            self.result(),
            self.result(),
            self.result(row={"document_id": "new", "status": "processing", "content_types": None}),
        ]
        reserved, retry, document, previous = repository.reserve_document(**self.upload)
        self.assertTrue(reserved and retry)
        self.assertEqual(document, {"document_id": "new", "status": "processing", "content_types": {}})
        self.assertEqual(previous, ["older", "old"])
        archive = self.connection.execute.call_args_list[3]
        self.assertIn("SET active_status = FALSE", str(archive.args[0]))
        self.assertEqual(archive.args[1], {"document_id": "old"})

    def test_retry_failure_exits_transaction_without_reading_a_replacement(self):
        for archive_count, replacement_count, detail, expected_calls in (
            (0, 1, "archived", 4),
            (1, 0, "replaced", 5),
        ):
            with self.subTest(detail=detail):
                self.connection.execute.reset_mock()
                self.connection.execute.side_effect = [
                    self.result(rowcount=0), self.result(row={"document_id": "old", "status": "failed"}),
                    self.result(rows=[]), self.result(rowcount=archive_count), self.result(rowcount=replacement_count),
                ]
                with self.assertRaisesRegex(LookupError, detail):
                    repository.reserve_document(**self.upload)
                self.assertEqual(self.connection.execute.call_count, expected_calls)
                self.assertIs(self.engine.begin.return_value.__exit__.call_args.args[0], LookupError)

    def test_processed_and_failed_updates_only_apply_to_active_upload(self):
        attempt = LLMAttempt(prompt="caption", provider="azure", model="model", requested_model="model", status="failed")
        metrics = {
            "chunks_created": 2, "content_types": {"text": 2}, "image_captions_generated": 0,
            "embeddings_generated": 2,
        }
        for status, update in (
            ("processed", lambda: repository.mark_document_processed("doc", metrics, llm_attempts=[attempt])),
            ("failed", lambda: repository.mark_document_failed("doc", llm_attempts=[attempt])),
        ):
            with self.subTest(status=status):
                self.connection.execute.return_value = self.result()
                update()
                statement, parameters = self.connection.execute.call_args.args
                self.assertIn(f"status = '{status}'", str(statement))
                self.assertIn("WHERE document_id = :document_id AND active_status IS TRUE", str(statement))
                self.assertEqual(parameters["document_id"], "doc")
                self.assertEqual(json.loads(parameters["llm_attempts"]), [attempt.model_dump(mode="json")])
                if status == "processed":
                    self.assertEqual(json.loads(parameters["content_types"]), metrics["content_types"])
                self.connection.execute.return_value = self.result(rowcount=0)
                with self.assertRaises(LookupError):
                    update()

    def test_list_excludes_failed_by_default_and_binds_explicit_filters(self):
        self.connection.execute.return_value = self.result(rows=[{"content_types": '{"image": 3}'}])
        self.assertEqual(repository.list_user_documents("owner"), [{"content_types": {"image": 3}}])
        self.assertIn("status <> 'failed'", str(self.connection.execute.call_args.args[0]))
        first, last = date(2025, 1, 1), date(2025, 1, 31)
        repository.list_user_documents(
            "owner", status="failed", filename="Market", content_type="application/pdf",
            created_at_from=first, created_at_to=last, limit=5, offset=3,
        )
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("filename ILIKE :filename", str(statement))
        self.assertEqual(parameters, {
            "user_id": "owner", "status": "failed", "filename": "%Market%", "content_type": "application/pdf",
            "created_at_from": first, "created_at_to": last, "limit": 5, "offset": 3,
        })

    def test_searchable_documents_require_active_embedded_content_and_apply_scope(self):
        self.connection.execute.return_value.scalar.side_effect = [True, False, True]
        for options, expected, bound in (
            ({"document_id": "one", "document_ids": ["other"]}, True, {"document_id": "one"}),
            ({"document_ids": ["two"]}, False, {"document_ids": ["two"]}),
            ({}, True, {}),
        ):
            with self.subTest(options=options):
                self.assertEqual(repository.has_searchable_user_documents("owner", **options), expected)
                statement, parameters = self.connection.execute.call_args.args
                self.assertIn("chunks_created > 0 AND embeddings_generated > 0", str(statement))
                self.assertIn("active_status IS TRUE", str(statement))
                self.assertEqual(parameters, {"user_id": "owner", **bound})

    def test_selectable_documents_short_circuits_empty_selection(self):
        self.assertEqual(repository.get_selectable_user_documents("owner", []), {})
        self.connection.execute.assert_not_called()
        self.connection.execute.return_value = self.result(rows=[{"document_id": "one", "filename": "Market.pdf"}])
        self.assertEqual(repository.get_selectable_user_documents("owner", ["one", "other"]), {"one": "Market.pdf"})
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("status = 'processed'", str(statement))
        self.assertEqual(parameters, {"user_id": "owner", "document_ids": ["one", "other"]})

    def test_owner_scoped_lookups_return_nothing_when_no_row_matches(self):
        document = {"filename": "Market.pdf", "content_type": "application/pdf", "file_data": b"fixture"}
        latest = {"document_id": "new", "filename": "Market.pdf", "chunks_created": 3}
        for lookup, row in (
            (lambda: repository.get_user_document("owner", "new"), document),
            (lambda: repository.get_latest_processed_user_document("owner"), latest),
        ):
            self.connection.execute.side_effect = [self.result(row=row), self.result()]
            self.assertEqual(lookup(), row)
            self.assertIsNone(lookup())
            statement, parameters = self.connection.execute.call_args.args
            self.assertIn("user_id = :user_id", str(statement))
            self.assertEqual(parameters["user_id"], "owner")

    def test_legacy_uniqueness_is_replaced_by_active_row_uniqueness(self):
        self.inspector.get_unique_constraints.return_value = [
            {"name": "old unique", "column_names": ["user_id", "content_hash"]},
            {"name": "keep", "column_names": ["filename"]},
        ]
        repository._ensure_table()
        commands = [call.args[0] for call in self.connection.exec_driver_sql.call_args_list]
        self.assertIn('DROP CONSTRAINT IF EXISTS "old unique"', commands[-2])
        self.assertNotIn("DROP CONSTRAINT IF EXISTS keep", "\n".join(commands))
        self.assertIn("WHERE active_status IS TRUE", commands[-1])


class DocumentEngineTests(TestCase):
    def test_engine_normalizes_driver_and_caches_pool(self):
        repository._get_engine.cache_clear()
        self.addCleanup(repository._get_engine.cache_clear)
        with patch.object(repository, "database_url", None), self.assertRaisesRegex(OSError, "DATABASE_URL"):
            repository.get_document_engine()
        with (
            patch.multiple(repository, database_url="postgresql+asyncpg://db.example.test/service",
                           database_timezone="Asia/Kolkata"),
            patch.object(repository, "create_engine") as factory,
        ):
            self.assertIs(repository.get_document_engine(), repository.get_document_engine())
            factory.assert_called_once()
            self.assertEqual(factory.call_args.args[0].drivername, "postgresql+psycopg2")
            self.assertEqual(factory.call_args.args[0].query["options"], "-c timezone=Asia/Kolkata")
            self.assertTrue(factory.call_args.kwargs["pool_pre_ping"])
