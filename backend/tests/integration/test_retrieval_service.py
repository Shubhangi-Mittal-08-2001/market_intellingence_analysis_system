from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, TextNode

from app.schema.retrieval import RetrievedEvidence
from app.service.retrieval import retrieval_service as service
from app.service.retrieval.errors import RetrievalMethodError
from app.service.retrieval.llamaindex_retrieval import EvidenceRetriever


class DocumentRetriever(BaseRetriever):
    def _retrieve(self, query_bundle):
        return [NodeWithScore(node=TextNode(
            id_="document-node", text="Retail demand", metadata={"document_id": "selected"},
        ))]


class RetrievalServiceTests(TestCase):
    def setUp(self):
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        self.has_docs = self.enterContext(patch.object(service, "has_searchable_user_documents", return_value=True))
        self.llm = self.enterContext(patch.object(service, "get_llama_index_llm", return_value=MockLLM()))
        self.enterContext(patch.object(service, "observation", side_effect=lambda *a, **kw: nullcontext(Mock())))
        self.index = self.enterContext(patch.object(service, "create_vector_index"))
        self.vector = self.enterContext(patch.object(service, "create_user_vector_retriever"))
        self.semantic = self.enterContext(patch.object(service, "create_vector_query_engine"))
        self.keyword = self.enterContext(patch.object(service, "create_keyword_retriever"))
        self.market = self.enterContext(patch.object(service, "retrieve_market_data"))
        self.structured = self.enterContext(patch.object(service, "retrieve_structured"))

    def test_semantic_scope_filters_mismatched_document_after_retrieval(self):
        response = SimpleNamespace(source_nodes=[
            NodeWithScore(node=TextNode(id_="one", text="Retail demand", metadata={"document_id": "selected"})),
            NodeWithScore(node=TextNode(id_="two", text="Other report", metadata={"document_id": "other"})),
        ])
        self.semantic.return_value.query.return_value = response
        plan, evidence = service.retrieve("  Retail Demand ", "owner", 5, selected_methods=["semantic"], document_ids=["selected"])
        self.assertEqual(plan.normalized_query, "retail demand")
        self.assertEqual([row.document_id for row in evidence], ["selected"])
        self.semantic.assert_called_once_with(
            self.index.return_value, "owner", 5, self.llm.return_value,
            document_id=None, document_ids=["selected"],
        )

    def test_excluded_and_unsearchable_sources_skip_engine_setup(self):
        self.has_docs.return_value = False
        _, results = service.retrieve("Retail demand", "owner", 5, selected_methods=["semantic", "bm25"])
        self.assertEqual(results, [])
        self.has_docs.assert_called_once_with("owner", document_id=None, document_ids=None)
        self.has_docs.reset_mock()
        _, results = service.retrieve("Retail demand", "owner", 5, selected_methods=["sql"], excluded_methods={"sql"})
        self.assertEqual(results, [])
        self.has_docs.assert_not_called()
        self.llm.assert_not_called()

    def test_market_sql_and_document_retrievers_fuse_with_scoping(self):
        market = RetrievedEvidence(text="Cedar", source="SQL", metadata={}, is_shared_market_data=True)
        self.vector.return_value = DocumentRetriever()
        self.keyword.return_value = DocumentRetriever()
        self.market.return_value = [market]
        plan, results = service.retrieve(
            "List competitor products", "owner", 5,
            selected_methods=["semantic", "bm25", "sql"], document_ids=["selected"],
        )
        self.assertEqual(plan.structured_query.target, "market_data")
        self.market.assert_called_once_with("list competitor products", 5)
        self.assertEqual({result.text for result in results}, {"Cedar", "Retail demand"})
        self.assertEqual({method for result in results for method in result.retrieval_methods}, {"semantic", "bm25", "sql"})

    def test_document_count_must_match_entire_selected_scope(self):
        def count(scope):
            return RetrievedEvidence(text="Count 1", source="SQL", metadata={"operation": "count"}, document_scope_ids=scope)
        self.structured.return_value = [count(("one",)), count(("one", "two"))]
        plan, results = service.retrieve(
            "How many documents?", "owner", 5, selected_methods=["sql"], document_ids=["one", "two"],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].document_scope_ids, ("one", "two"))
        self.structured.assert_called_once_with("owner", plan.structured_query, 5, document_ids=["one", "two"])

    def test_all_method_failures_surface_but_partial_failure_keeps_evidence(self):
        self.structured.side_effect = RuntimeError("SQL unavailable")
        with self.assertRaises(RetrievalMethodError):
            service.retrieve("List documents", "owner", 5, selected_methods=["sql"])
        result = RetrievedEvidence(text="Market notes", source="Report", metadata={})
        self.keyword.return_value = EvidenceRetriever(lambda _: [result], 5)
        _, evidence = service.retrieve("List documents", "owner", 5, selected_methods=["bm25", "sql"])
        self.assertEqual([row.text for row in evidence], ["Market notes"])
        self.semantic.return_value.query.side_effect = RuntimeError("vector unavailable")
        with self.assertRaises(RetrievalMethodError) as raised:
            service.retrieve("Retail demand", "owner", 5, selected_methods=["semantic"])
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
