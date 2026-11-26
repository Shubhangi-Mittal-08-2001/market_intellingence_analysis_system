from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from llama_index.core.vector_stores.types import FilterOperator, MetadataFilter
from sqlalchemy import Column, MetaData, Table, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url

from app.config import vector_store as vectors
from app.service.retrieval import vector_table


class VectorStoreFactoryTests(TestCase):
    def test_vector_table_uses_shared_engine_and_llamaindex_table_name(self):
        engine = Mock(dialect=postgresql.dialect())
        with (
            patch.object(vector_table, "get_document_engine", return_value=engine) as get_engine,
            patch.object(vector_table, "vector_store_table_name", "Market_Embeddings"),
        ):
            self.assertEqual(vector_table.get_vector_table(), (engine, "public.data_market_embeddings"))
        get_engine.assert_called_once_with()

    def setUp(self):
        self.connection = Mock()
        self.store = Mock()
        self.store.client.dialect = postgresql.dialect()
        self.store.client.begin.return_value = nullcontext(self.connection)
        self.store._table_class.__table__ = SimpleNamespace(schema="test schema", name="embeddings")
        self.factory = self.enterContext(patch.object(
            vectors.ParameterizedMetadataPGVectorStore, "from_params", return_value=self.store,
        ))
        self.listen = self.enterContext(patch.object(vectors.event, "listen"))
        self.enterContext(patch.multiple(
            vectors, database_url="postgresql://example.test/fixture?sslmode=require&channel_binding=require",
            database_timezone="Asia/Kolkata",
        ))
        for cached in (vectors.create_vector_store, vectors.get_retrieval_vector_store):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def test_read_store_sets_timeout_hooks_and_translates_driver_options(self):
        self.assertIs(vectors.get_retrieval_vector_store(), vectors.get_retrieval_vector_store())
        self.factory.assert_called_once()
        options = self.factory.call_args.kwargs
        self.assertFalse(options["perform_setup"])
        self.assertEqual(options["create_engine_kwargs"], {"pool_timeout": 5})
        sync = make_url(options["connection_string"])
        asynchronous = make_url(options["async_connection_string"])
        self.assertEqual(sync.drivername, "postgresql+psycopg2")
        self.assertEqual(sync.query["options"], "-c timezone=Asia/Kolkata")
        self.assertEqual(sync.query["connect_timeout"], "5")
        self.assertEqual(asynchronous.drivername, "postgresql+asyncpg")
        self.assertEqual(dict(asynchronous.query), {"ssl": "require", "prepared_statement_cache_size": "0"})
        self.listen.assert_any_call(self.store.client, "begin", vectors._set_retrieval_statement_timeout)
        self.listen.assert_any_call(self.store._async_engine.sync_engine, "do_connect", vectors._set_asyncpg_connection_defaults)
        self.connection.exec_driver_sql.assert_not_called()

    def test_ingestion_setup_adds_audit_columns_to_quoted_table(self):
        self.assertIs(vectors.create_vector_store(), self.store)
        self.assertTrue(self.factory.call_args.kwargs["perform_setup"])
        commands = [call.args[0] for call in self.connection.exec_driver_sql.call_args_list]
        self.assertEqual(len(commands), 3)
        for command, field in zip(commands, ("active_status", "created_at", "updated_at"), strict=True):
            self.assertIn(f'ALTER TABLE "test schema".embeddings ADD COLUMN IF NOT EXISTS {field}', command)
        self.listen.assert_called_once()

    def test_missing_configuration_and_async_engine_report_distinct_errors(self):
        with patch.object(vectors, "database_url", None), self.assertRaisesRegex(OSError, "DATABASE_URL"):
            vectors.get_retrieval_vector_store()
        self.factory.assert_not_called()
        self.store._async_engine = None
        with self.assertRaisesRegex(RuntimeError, "async engine"):
            vectors.get_retrieval_vector_store()

    def test_timeout_hooks_preserve_other_connection_settings(self):
        params = {"server_settings": {"application_name": "fixture"}, "timeout": 9}
        vectors._set_asyncpg_connection_defaults(None, None, [], params)
        self.assertEqual(params, {"server_settings": {
            "application_name": "fixture", "timezone": "Asia/Kolkata",
        }, "timeout": 9})
        vectors._set_retrieval_statement_timeout(self.connection)
        self.connection.exec_driver_sql.assert_called_once_with("SET LOCAL statement_timeout = '20000ms'")

    def test_filters_bind_metadata_values_and_require_active_rows(self):
        table = Table("nodes", MetaData(), Column("metadata_", postgresql.JSONB))
        store = SimpleNamespace(_table_class=SimpleNamespace(metadata_=table.c.metadata_))
        clause = vectors.ParameterizedMetadataPGVectorStore._build_filter_clause(
            store, MetadataFilter(key="user_id", value="owner"),
        )
        query = vectors._filter_active_embeddings(select(table).where(clause), SimpleNamespace(__tablename__="nodes"))
        compiled = query.compile(dialect=postgresql.dialect())
        self.assertIn('"nodes".active_status IS TRUE', str(compiled))
        self.assertNotIn("owner", str(compiled))
        self.assertIn("owner", compiled.params.values())
        for invalid in (
            MetadataFilter(key="other", value="owner"),
            MetadataFilter(key="document_id", value=3),
            MetadataFilter(key="user_id", value="owner", operator=FilterOperator.NE),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                vectors.ParameterizedMetadataPGVectorStore._build_filter_clause(store, invalid)
