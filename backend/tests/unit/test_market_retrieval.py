from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.service.retrieval import market_sql_retriever as market
from app.service.retrieval.errors import RetrievalMethodError


class MarketRetrievalTests(TestCase):
    def setUp(self):
        self.engine = Mock()
        self.span = Mock()
        self.enterContext(patch.object(market, "_create_market_query_engine", return_value=self.engine))
        self.enterContext(patch.object(market, "_market_columns_by_table", return_value={"competitors": {"name"}}))
        self.enterContext(patch.object(market, "observation", side_effect=lambda *a, **kw: nullcontext(self.span)))

    def result(self, sql, columns, rows):
        self.engine.query.return_value = SimpleNamespace(metadata={
            "result": rows, "col_keys": columns, "sql_query": sql,
            "executed_sql": sql + " LIMIT 100", "tables": ("competitors",),
        })

    def test_duplicate_keys_merge_identical_rows_but_keep_conflicting_values(self):
        self.result(
            "SELECT c.name FROM competitors AS c", ["name", "__pk_competitors_id"],
            [("Cedar", 1), ("Cedar", 1), ("Juniper", 1), ("Cedar", 2)],
        )
        evidence = market.retrieve_market_data("List competitor names", 10)
        self.assertEqual([row.metadata["name"] for row in evidence], ["Cedar", "Juniper", "Cedar"])
        self.assertEqual([row.metadata["record_primary_keys"] for row in evidence], [
            {"competitors_id": 1}, {"competitors_id": 1}, {"competitors_id": 2},
        ])
        self.assertEqual([len(row.metadata["data_quality_flags"]) for row in evidence], [1, 1, 0])
        for row in evidence:
            self.assertEqual(row.source_references, ["competitors.name"])
            self.assertTrue(row.is_shared_market_data)
            self.assertNotIn("__pk_", row.text)
        self.assertEqual(self.span.update.call_args.kwargs["output"]["result_count"], 3)

    def test_unrequested_computed_outputs_are_removed_but_requested_counts_survive(self):
        sql = "SELECT name, COUNT(*) AS total FROM competitors GROUP BY name"
        self.result(sql, ["name", "total"], [("Cedar", 3)])
        row, = market.retrieve_market_data("Show competitor names", 5)
        self.assertEqual(row.text, "name: Cedar")
        self.assertNotIn("total", row.metadata)
        row, = market.retrieve_market_data("Count competitors by name", 5)
        self.assertEqual(row.metadata["total"], 3)

    def test_empty_result_differs_from_discarded_computed_output(self):
        self.result("SELECT name FROM competitors", ["name"], [])
        row, = market.retrieve_market_data("Show competitor names", 5)
        self.assertEqual(row.metadata["result_count"], 0)
        self.assertEqual(row.source_references, ["competitors"])
        self.result("SELECT COUNT(*) AS total FROM competitors", ["total"], [(4,)])
        self.assertEqual(market.retrieve_market_data("Show competitor names", 5), [])

    def test_missing_metadata_and_malformed_shape_raise_safe_errors(self):
        self.engine.query.return_value = SimpleNamespace(metadata=None)
        with self.assertRaises(RetrievalMethodError) as raised:
            market.retrieve_market_data("Show competitors", 5)
        self.assertIn("incomplete execution metadata", str(raised.exception.__cause__))
        self.result("SELECT name FROM competitors", ["name"], [("Cedar", 1)])
        with self.assertRaises(RetrievalMethodError) as raised:
            market.retrieve_market_data("Show competitors", 5)
        self.assertIn("invalid shape", str(raised.exception.__cause__))

    def test_driver_error_logging_redacts_connection_credentials(self):
        self.engine.query.side_effect = RuntimeError(
            "could not connect postgresql://user:fixture-secret@db.example.test/app password=second-secret"
        )
        with self.assertLogs(market.logger, level="ERROR") as logs, self.assertRaises(RetrievalMethodError):
            market.retrieve_market_data("Show competitors", 5)
        self.assertNotIn("fixture-secret", logs.output[0])
        self.assertNotIn("second-secret", logs.output[0])
        self.assertIn("postgresql://<redacted>@db.example.test", logs.output[0])


class MarketExecutionTests(TestCase):
    def test_query_executes_read_only_with_bounded_timeout_and_expanding_parameters(self):
        result = Mock()
        result.keys.return_value = ["title", "count"]
        result.fetchall.return_value = [("Verbose title", 2), (None, 0)]
        connection = Mock()
        connection.begin.return_value = nullcontext()
        connection.execute.return_value = result
        engine = Mock()
        engine.connect.return_value = nullcontext(connection)
        database = Mock()
        database.truncate_word.return_value = "Verbose"
        command = "SELECT title, count FROM documents WHERE document_id IN :document_ids"
        options = {"document_ids": ["one", "two"]}
        with patch.object(market, "observation", return_value=nullcontext()):
            output, metadata = market.execute_nl2sql(database, engine, command, ("documents",), options, max_column_length=7)
        self.assertEqual([call.args[0] for call in connection.exec_driver_sql.call_args_list], [
            "SET TRANSACTION READ ONLY", "SET LOCAL statement_timeout = '10000ms'",
        ])
        statement, parameters = connection.execute.call_args.args
        self.assertIn("POSTCOMPILE_document_ids", str(statement))
        self.assertEqual(parameters, options)
        database.truncate_word.assert_called_once_with("Verbose title", length=7)
        self.assertEqual(output, "[('Verbose', 2), (None, 0)]")
        self.assertEqual(metadata, {
            "executed_sql": command, "result": [("Verbose", 2), (None, 0)],
            "col_keys": ["title", "count"], "tables": ("documents",),
        })
