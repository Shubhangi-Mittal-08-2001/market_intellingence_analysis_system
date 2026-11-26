from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from sqlalchemy.dialects import postgresql

from app.service.query_management import llm_storage_migration as migration


class LlmStorageMigrationTests(TestCase):
    def setUp(self):
        self.connection = Mock(dialect=postgresql.dialect())
        self.engine = MagicMock()
        self.engine.begin.return_value.__enter__.return_value = self.connection
        self.inspector = Mock()
        self.enterContext(patch.object(migration, "inspect", return_value=self.inspector))
        self.factory = self.enterContext(patch.object(migration, "create_engine", return_value=self.engine))
        self.enterContext(patch.multiple(
            migration, query_table_name="query history", query_execution_table_name="query execution",
            document_table_name="uploads", database_url="postgresql://db-pooler.example.test/app",
        ))

    def configure_columns(self, columns):
        self.inspector.get_columns.side_effect = lambda table: [
            {"name": name} for name in columns[table]
        ]

    def test_legacy_backfill_only_references_columns_present_in_each_table(self):
        self.configure_columns({"query history": ["llm_provider"], "query execution": ["llm_model"], "uploads": []})
        migration.migrate_llm_storage(self.connection)
        commands = [call.args[0] for call in self.connection.exec_driver_sql.call_args_list]
        self.assertEqual(len(commands), 5)
        self.assertIn('ALTER TABLE "query history" ADD COLUMN IF NOT EXISTS llm_attempts', commands[0])
        self.assertIn("ALTER TABLE uploads ADD COLUMN IF NOT EXISTS llm_attempts", commands[1])
        self.assertIn("q.llm_provider", commands[2])
        self.assertIn("x.llm_model", commands[2])
        self.assertNotIn("q.llm_model", commands[2])
        self.assertNotIn("x.llm_provider", commands[2])
        self.assertIn("WHERE q.llm_attempts = '[]'::JSONB", commands[2])
        self.assertIn('ALTER TABLE "query history" DROP COLUMN IF EXISTS llm_provider', commands[3])
        self.assertIn('ALTER TABLE "query execution" DROP COLUMN IF EXISTS llm_provider', commands[4])

    def test_repeated_migration_avoids_backfill_without_legacy_columns(self):
        self.configure_columns({"query history": ["llm_attempts"], "query execution": [], "uploads": ["llm_attempts"]})
        migration.migrate_llm_storage(self.connection)
        commands = [call.args[0] for call in self.connection.exec_driver_sql.call_args_list]
        self.assertEqual(len(commands), 4)
        self.assertTrue(all(statement.startswith("ALTER TABLE") for statement in commands))

    def test_command_uses_direct_connection_and_disposes_after_verification(self):
        self.configure_columns({"query history": ["llm_attempts"], "query execution": [], "uploads": ["llm_attempts"]})
        self.enterContext(patch("builtins.print"))
        migration.main()
        url, = self.factory.call_args.args
        self.assertEqual(url.host, "db.example.test")
        self.assertEqual(url.drivername, "postgresql+psycopg2")
        self.assertEqual(self.factory.call_args.kwargs["connect_args"], {"connect_timeout": 8})
        self.engine.dispose.assert_called_once_with()

    def test_verification_failures_exit_transaction_with_error_and_dispose(self):
        for invalid, message in (
            ({"query execution": ["llm_model"]}, "Legacy LLM columns remain"),
            ({"uploads": []}, "Missing llm_attempts"),
        ):
            with self.subTest(invalid=invalid):
                self.engine.reset_mock()
                self.configure_columns({
                    "query history": ["llm_attempts"], "query execution": [], "uploads": ["llm_attempts"], **invalid,
                })
                with self.assertRaisesRegex(RuntimeError, message):
                    migration.main()
                self.assertIs(self.engine.begin.return_value.__exit__.call_args.args[0], RuntimeError)
                self.engine.dispose.assert_called_once_with()

    def test_command_requires_database_configuration(self):
        with patch.object(migration, "database_url", None), self.assertRaisesRegex(RuntimeError, "DATABASE_URL"):
            migration.main()
        self.factory.assert_not_called()
