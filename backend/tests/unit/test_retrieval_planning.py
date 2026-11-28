from datetime import date
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.service.retrieval import query_scope
from app.service.retrieval.errors import InvalidQueryError
from app.service.retrieval.query_processor import classify_query, normalize_query
from app.service.retrieval.retrieval_planner import build_retrieval_plan


class RetrievalPlanningTests(TestCase):
    def test_explicit_market_sources_use_market_tables_alongside_reports(self):
        for query in (
            "Compare competitor market shares from SQL with the uploaded strategy report.",
            "What does the release report say about forecasting, and what score does the market dataset record?",
        ):
            with self.subTest(query=query):
                plan = build_retrieval_plan(query, selected_methods=["sql", "semantic"])
                self.assertEqual(plan.structured_query.target, "market_data")
        plan = build_retrieval_plan("Count processed uploads from the database", selected_methods=["sql"])
        self.assertEqual(plan.structured_query.target, "document_metadata")

    def test_unicode_and_whitespace_normalization(self):
        self.assertEqual(normalize_query("  ＭＡＲＫＥＴ\n   Straße  "), "market strasse")
        with self.assertRaises(ValueError):
            normalize_query("  !? ")

    def test_rules_select_retrieval_methods_without_a_provider(self):
        cases = (
            ("summarize my uploaded documents", {"semantic"}),
            ('summarize my uploaded documents for "pricing"', {"semantic", "bm25"}),
            ("what is churn?", {"bm25"}),
            ("how many processed documents are there?", {"sql"}),
            ("find the phrase 'market expansion'", {"bm25"}),
            ("when will adoption reach maturity?", {"semantic"}),
        )
        with patch("app.service.retrieval.query_processor._classify_ambiguous_query") as ambiguous:
            for query, expected in cases:
                with self.subTest(query=query):
                    self.assertEqual(set(classify_query(query).retrieval_methods), expected)
            ambiguous.assert_not_called()

    def test_explicit_methods_are_deduplicated_and_ordered(self):
        plan = build_retrieval_plan(
            "List documents", selected_methods=["sql", "bm25", "semantic", "sql"]
        )
        self.assertEqual(plan.retrieval_methods, ["semantic", "bm25", "sql"])
        self.assertEqual(plan.query_type, "hybrid")
        self.assertTrue(plan.sql_required)
        self.assertTrue(plan.semantic_search_required)
        self.assertTrue(plan.keyword_search_required)
        self.assertEqual(len(plan.execution_plan), 3)
        with self.assertRaises(ValueError):
            build_retrieval_plan("List documents", selected_methods=[])

    def test_structured_document_filters_and_date_range(self):
        plan = build_retrieval_plan(
            "How many oldest processed pdf documents named annual report "
            "with uploads between 01-02-2025 and 28-02-2025 excluding failed",
            selected_methods=["sql"],
        )
        spec = plan.structured_query
        self.assertEqual(spec.target, "document_metadata")
        self.assertEqual(spec.operation, "count")
        self.assertEqual(spec.sort_direction, "asc")
        self.assertEqual(spec.status, "processed")
        self.assertEqual(spec.exclude_status, "failed")
        self.assertEqual(spec.content_type, "application/pdf")
        self.assertEqual(spec.filename_contains, "annual report")
        self.assertEqual(spec.created_at_from, date(2025, 2, 1))
        self.assertEqual(spec.created_at_to, date(2025, 2, 28))

    def test_date_filters_handle_single_and_open_ended_dates(self):
        for qualifier, expected in (
            ("on", (date(2025, 2, 1), date(2025, 2, 1))),
            ("since", (date(2025, 2, 1), None)),
            ("before", (None, date(2025, 2, 1))),
        ):
            with self.subTest(qualifier=qualifier):
                spec = build_retrieval_plan(
                    f"List documents uploaded {qualifier} 01-02-2025",
                    selected_methods=["sql"],
                ).structured_query
                self.assertEqual((spec.created_at_from, spec.created_at_to), expected)

    def test_invalid_dates_fail_before_retrieval(self):
        for query in (
            "List documents on 31-02-2025",
            "List documents between 20-02-2025 and 01-02-2025",
        ):
            with self.subTest(query=query), self.assertRaises(InvalidQueryError):
                build_retrieval_plan(query, selected_methods=["sql"])


class QueryScopeTests(TestCase):
    def setUp(self):
        self.query = "Compare prices in Japan and tell me a joke."
        self.messages = [
            {"role": "system", "content": "Classify the request."},
            {"role": "user", "content": self.query},
        ]
        self.compile = Mock(return_value=self.messages)
        client = Mock()
        client.get_prompt.return_value.compile = self.compile
        self.enterContext(patch.object(query_scope, "get_client", return_value=client))
        self.complete = self.enterContext(patch.object(query_scope, "chat_completion"))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))

    def set_response(self, content):
        self.complete.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")]
        )

    def test_mixed_scope_preserves_verbatim_research(self):
        self.set_response('{"disposition":"mixed","research_excerpts":["Compare prices in Japan"]}')
        decision = query_scope.classify_query_scope(self.query)
        self.assertEqual(decision.disposition, "mixed")
        self.assertEqual(decision.mixed_parts(self.query), ("Compare prices in Japan", "and tell me a joke."))
        self.compile.assert_called_once_with(query=self.query)
        self.assertEqual(self.complete.call_args.kwargs["messages"], self.messages)

    def test_out_of_scope_uses_service_controlled_reply(self):
        self.set_response('{"disposition":"out_of_scope","response":"arbitrary provider reply"}')
        decision = query_scope.classify_query_scope(self.query)
        self.assertEqual(decision.disposition, "out_of_scope")
        self.assertIn("outside that scope", decision.response)

    def test_invalid_provider_responses_fail_closed(self):
        for response in (
            None,
            "invalid JSON",
            '{"disposition":"unavailable"}',
            '{"disposition":"mixed","research_excerpts":["paraphrased text"]}',
        ):
            with self.subTest(response=response):
                self.set_response(response)
                decision = query_scope.classify_query_scope(self.query)
                self.assertEqual(decision.disposition, "unavailable")
                self.assertIn("temporarily", decision.response)

    def test_invalid_prompt_skips_provider_call(self):
        self.compile.return_value = self.messages[:1]
        self.assertEqual(query_scope.classify_query_scope(self.query).disposition, "unavailable")
        self.complete.assert_not_called()
