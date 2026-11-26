from datetime import date, datetime
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

from sqlalchemy.dialects import postgresql

from app.schema.retrieval import StructuredQuerySpec
from app.service.retrieval import sql_retriever
from app.service.retrieval.errors import RetrievalMethodError


class StructuredRetrievalTests(TestCase):
    def setUp(self):
        self.engine = Mock(dialect=postgresql.dialect())
        self.database = Mock()
        self.execute = self.enterContext(patch.object(sql_retriever, "execute_nl2sql"))
        self.enterContext(patch.object(sql_retriever, "get_document_engine", return_value=self.engine))
        self.enterContext(patch.object(sql_retriever, "SQLDatabase", return_value=self.database))
        self.enterContext(patch.object(sql_retriever, "document_table_name", "uploaded documents"))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))

    def set_rows(self, columns, rows):
        self.execute.return_value = ("", {"col_keys": columns, "result": rows, "executed_sql": "SELECT fixture"})

    def test_zero_count_is_evidence_with_selected_document_scope(self):
        self.set_rows(["result_count"], [(0,)])
        spec = StructuredQuerySpec(operation="count", content_type="application/pdf")
        evidence, = sql_retriever.retrieve_structured("owner", spec, 10, ["doc-1", "doc-1", "doc-2"])
        self.assertEqual(evidence.metadata["result_count"], 0)
        self.assertEqual(evidence.document_scope_ids, ("doc-1", "doc-2"))
        self.assertEqual(evidence.retrieval_methods, ["sql"])
        self.assertIn("among the selected documents (application/pdf): 0", evidence.text)
        database, engine, command, tables, parameters = self.execute.call_args.args
        self.assertIs(database, self.database)
        self.assertIs(engine, self.engine)
        self.assertEqual(tables, ("uploaded documents",))
        self.assertIn('COUNT(*) AS result_count FROM "uploaded documents"', command)
        self.assertIn("user_id = :user_id AND active_status IS TRUE", command)
        self.assertIn("document_id IN :document_ids", command)
        self.assertNotIn("LIMIT", command)
        self.assertEqual(parameters, {
            "user_id": "owner", "document_ids": ["doc-1", "doc-2"], "content_type": "application/pdf",
        })

    def test_list_binds_filters_caps_limit_and_serializes_document_metadata(self):
        document_id = UUID(int=1)
        self.set_rows(
            ["document_id", "filename", "content_type", "status", "created_at", "size_bytes",
             "chunks_created", "content_types"],
            [(document_id, "Market.pdf", "application/pdf", "processed", datetime(2025, 3, 1), 50, 2, '{"text": 2}')],
        )
        first, last = date(2025, 3, 1), date(2025, 3, 31)
        spec = StructuredQuerySpec(
            operation="list", sort_direction="asc", status="processed", exclude_status="failed",
            filename_contains="Market", created_at_from=first, created_at_to=last,
        )
        evidence, = sql_retriever.retrieve_structured("owner", spec, 200)
        self.assertEqual(evidence.document_id, str(document_id))
        self.assertEqual(evidence.source_references, [str(document_id), "Market.pdf"])
        self.assertEqual(evidence.metadata["created_at"], "01-03-2025")
        self.assertEqual(evidence.metadata["content_types"], '{"text": 2}')
        self.assertEqual(evidence.metadata["executed_sql"], "SELECT fixture")
        command, _, parameters = self.execute.call_args.args[2:]
        for fragment in (
            "status = :status", "status <> :exclude_status", "LOWER(:filename_contains)",
            ">= :created_at_from", "<= :created_at_to", "ORDER BY created_at ASC, document_id ASC",
        ):
            self.assertIn(fragment, command)
        self.assertEqual(parameters, {
            "user_id": "owner", "status": "processed", "exclude_status": "failed",
            "filename_contains": "Market", "created_at_from": first, "created_at_to": last, "limit": 100,
        })

    def test_no_matches_are_distinguished_from_retrieval_failure(self):
        self.set_rows(["document_id"], [])
        evidence, = sql_retriever.retrieve_structured("owner", StructuredQuerySpec(operation="list"), 4)
        self.assertEqual(evidence.metadata["result_count"], 0)
        self.assertIn("No active documents matched", evidence.text)
        self.assertIn("ORDER BY created_at DESC", self.execute.call_args.args[2])
        failure = RuntimeError("database offline")
        self.execute.side_effect = failure
        with self.assertRaises(RetrievalMethodError) as raised:
            sql_retriever.retrieve_structured("owner", StructuredQuerySpec(operation="list"), 4)
        self.assertIs(raised.exception.__cause__, failure)

    def test_mismatched_column_and_row_counts_raise_a_retrieval_error(self):
        self.set_rows(["result_count"], [(1, 2)])
        with self.assertRaises(RetrievalMethodError) as raised:
            sql_retriever.retrieve_structured("owner", StructuredQuerySpec(operation="count"), 4)
        self.assertIsInstance(raised.exception.__cause__, ValueError)
