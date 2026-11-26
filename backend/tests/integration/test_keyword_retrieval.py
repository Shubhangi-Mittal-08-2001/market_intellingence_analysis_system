from contextlib import nullcontext
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from app.service.retrieval import keyword_retriever
from app.service.retrieval.errors import RetrievalMethodError


class KeywordRetrievalTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.connection = Mock()
        self.connection.begin.return_value = nullcontext()
        engine = Mock()
        engine.connect.return_value = nullcontext(self.connection)
        self.table = self.enterContext(patch.object(keyword_retriever, "get_vector_table", return_value=(engine, "nodes")))
        self.rows = self.connection.execute.return_value

    async def test_bm25_ranks_returned_candidates_and_preserves_node_metadata(self):
        self.rows.mappings.return_value = [
            {"node_id": "one", "text": "forecast forecast forecast", "metadata_": '{"document_id":"doc-a"}'},
            {"node_id": "two", "text": "Market share estimates", "metadata_": {"document_id": "doc-b"}},
            {"node_id": None, "text": "forecast", "metadata_": None},
        ]
        retriever = keyword_retriever.create_keyword_retriever("owner", 1, document_ids=["doc-a", "doc-b"])
        self.table.assert_not_called()
        hits = await retriever.aretrieve("forecast")
        self.assertEqual([hit.node.node_id for hit in hits], ["one"])
        self.assertEqual(hits[0].node.metadata["document_id"], "doc-a")
        statement, bound = self.connection.execute.call_args.args
        self.assertIn("active_status IS TRUE", str(statement))
        self.assertIn("metadata_ ->> 'user_id' = :user_id", str(statement))
        self.assertEqual(bound, {
            "user_id": "owner", "candidate_limit": 2000, "document_id_0": "doc-a",
            "document_id_1": "doc-b", "term_0": "forecast",
        })

    def test_exact_phrase_is_bound_and_empty_candidates_return_no_hits(self):
        self.rows.mappings.return_value = []
        retriever = keyword_retriever.create_keyword_retriever("owner", 5, exact_match=True, document_id="doc-a")
        for query in ('Find "Market Share"', "find the exact phrase Market Share"):
            with self.subTest(query=query):
                self.assertEqual(retriever.retrieve(query), [])
                statement, bound = self.connection.execute.call_args.args
                self.assertIn("POSITION(LOWER(:exact_phrase) IN LOWER(text))", str(statement))
                self.assertEqual(bound["exact_phrase"], "market share" if '"' in query else "Market Share")
                self.assertEqual(bound["document_id"], "doc-a")

    def test_punctuation_only_query_never_opens_a_database_connection(self):
        retriever = keyword_retriever.create_keyword_retriever("owner", 5)
        self.assertEqual(retriever.retrieve("!?"), [])
        self.table.assert_not_called()

    def test_nonobject_metadata_reports_retrieval_failure(self):
        self.rows.mappings.return_value = [{"node_id": "one", "text": "forecast", "metadata_": "[]"}]
        retriever = keyword_retriever.create_keyword_retriever("owner", 5)
        with self.assertRaises(RetrievalMethodError) as raised:
            retriever.retrieve("forecast")
        self.assertIsInstance(raised.exception.__cause__, ValueError)
