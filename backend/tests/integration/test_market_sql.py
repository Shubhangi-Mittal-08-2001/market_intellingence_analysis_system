from unittest import TestCase
from unittest.mock import patch

from sqlalchemy import create_engine, text

from app.service.retrieval import market_sql_retriever as market


class MarketSqlIntegrationTests(TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        self.addCleanup(self.engine.dispose)
        self.enterContext(patch.object(market, "get_document_engine", return_value=self.engine))
        for cached in (
            market._market_schema_columns,
            market._market_columns_by_table,
            market._market_schema_primary_keys,
        ):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        with self.engine.begin() as connection:
            for table in market.MARKET_DATA_TABLES:
                connection.exec_driver_sql(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT)")
            connection.execute(
                text("INSERT INTO competitors (id, name) VALUES (:id, :name)"),
                [{"id": 1, "name": "Cedar"}, {"id": 2, "name": "Juniper"}],
            )

    def test_validated_query_executes_against_an_inspected_schema(self):
        query, tables = market._validate_market_query(
            "SELECT c.name FROM competitors AS c ORDER BY c.id LIMIT 1"
        )
        self.assertEqual(tables, ("competitors",))
        with self.engine.connect() as connection:
            rows = [dict(row) for row in connection.execute(text(query)).mappings()]
        self.assertEqual(rows, [{"name": "Cedar", "__pk_competitors_id": 1}])

    def test_aggregate_keeps_result_shape(self):
        query, tables = market._validate_market_query(
            "SELECT COUNT(*) AS competitor_count FROM competitors"
        )
        self.assertEqual(tables, ("competitors",))
        self.assertIn("LIMIT 100", query)
        with self.engine.connect() as connection:
            row = dict(connection.execute(text(query)).mappings().one())
        self.assertEqual(row, {"competitor_count": 2})

    def test_unknown_column_is_detected_before_execution(self):
        with self.assertRaisesRegex(ValueError, r"competitors\.unavailable_field"):
            market._validate_market_query("SELECT c.unavailable_field FROM competitors AS c")
