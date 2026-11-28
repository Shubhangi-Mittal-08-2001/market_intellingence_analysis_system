from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

from app.guardrails.query import QueryGuardrailError
from app.schema.retrieval import RAGQueryRequest, RetrievedEvidence
from app.service.query_management.errors import QueryLogPersistenceError
from app.service.retrieval import query_service
from app.service.retrieval.errors import InvalidDocumentSelectionError
from app.service.retrieval.query_progress import progress_listener
from app.service.retrieval.query_scope import QueryScopeDecision


class QueryExecutionEdgesTests(TestCase):
    def setUp(self):
        self.scope = self.enterContext(patch.object(query_service, "classify_query_scope"))
        self.begin = self.enterContext(patch.object(query_service, "begin_query_log"))
        self.fail = self.enterContext(patch.object(query_service, "fail_query_log"))
        self.documents = self.enterContext(patch.object(query_service, "get_selectable_user_documents"))
        self.context = self.enterContext(patch.object(query_service, "get_session_summary", return_value="Earlier research"))
        self.process = self.enterContext(patch.object(query_service, "process_in_scope_query"))
        self.enterContext(patch.object(query_service, "observation", side_effect=lambda *a, **kw: nullcontext(Mock())))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        self.session = UUID(int=1)
        self.document = UUID(int=2)
        self.stages = []
        token = progress_listener.set(self.stages.append)
        self.addCleanup(progress_listener.reset, token)

    def request(self, text, documents=()):
        return RAGQueryRequest(query=text, session_id=self.session, document_ids=list(documents))

    def test_scope_block_stops_before_document_checks_and_persistence(self):
        self.scope.return_value = QueryScopeDecision(disposition="blocked")
        with self.assertRaises(QueryGuardrailError):
            query_service.execute_query(self.request("Compare pricing", [self.document]), "owner")
        self.documents.assert_not_called()
        self.begin.assert_not_called()
        self.assertEqual(self.stages, ["validate", "scope"])

    def test_out_of_scope_query_takes_scope_reply_path(self):
        self.scope.return_value = QueryScopeDecision(disposition="out_of_scope")
        with patch.object(query_service, "complete_nonretrieval_query_log"):
            response = query_service.execute_query(self.request("Write a baking book"), "owner")
        self.assertEqual(response.answer_status, "out_of_scope")
        self.assertEqual(self.stages, ["validate", "scope", "scope_reply", "finalize"])
        self.process.assert_not_called()

    def test_owned_selection_is_required_before_persistence(self):
        self.scope.return_value = QueryScopeDecision(disposition="in_scope")
        self.documents.return_value = {}
        with self.assertRaises(InvalidDocumentSelectionError):
            query_service.execute_query(self.request("Compare pricing", [self.document]), "owner")
        self.documents.assert_called_once_with("owner", [str(self.document)])
        self.begin.assert_not_called()

    def test_mixed_query_uses_research_excerpt_and_preserves_original_failure(self):
        self.scope.return_value = QueryScopeDecision(disposition="mixed", research_excerpts=["Compare pricing"])
        self.documents.return_value = {str(self.document): "Market.pdf"}
        error = RuntimeError("provider failed")
        self.process.side_effect = error
        self.fail.side_effect = QueryLogPersistenceError()
        with self.assertRaises(RuntimeError) as raised:
            query_service.execute_query(self.request("Compare pricing and tell a joke", [self.document]), "owner")
        self.assertIs(raised.exception, error)
        self.assertEqual(self.begin.call_args.kwargs["query"], "Compare pricing and tell a joke")
        self.assertEqual(self.process.call_args.kwargs["query"], "Compare pricing")
        self.assertEqual(self.process.call_args.kwargs["session_summary"], "Earlier research")
        self.assertEqual(self.stages, ["validate", "scope", "mixed_scope", "context"])
        self.assertEqual(self.fail.call_args.kwargs["error_stage"], "processing")
        self.assertEqual(self.fail.call_args.kwargs["query_id"], self.begin.call_args.kwargs["query_id"])

    def test_citation_adapts_page_and_url_and_redacts_excerpt(self):
        evidence = RetrievedEvidence(
            text="Analyst: a@example.com", source="Market report",
            metadata={"page": 4, "evidence_origin": "MCP", "publisher": "Publisher", "publication_date": "2025-01-01"},
            source_references=["https://example.com/report", "https://example.com/report"],
        )
        citation = query_service._source_citation(2, evidence)
        self.assertEqual(citation.citation_id, "S2")
        self.assertEqual(citation.page_number, 5)
        self.assertEqual(citation.original_url, "https://example.com/report")
        self.assertEqual(citation.publisher, "Publisher")
        self.assertEqual(citation.source_references, ["https://example.com/report"])
        self.assertEqual(citation.excerpt, "Analyst: [redacted]")
        self.assertIsNone(query_service._page_number({"page": "4"}))
