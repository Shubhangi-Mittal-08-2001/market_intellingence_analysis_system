from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.service.retrieval import query_processor as intent
from app.service.retrieval.errors import QueryPlanningError


class QueryIntentTests(TestCase):
    def setUp(self):
        self.client = Mock()
        self.prompt = self.client.get_prompt.return_value
        self.prompt.compile.side_effect = lambda *, query: [
            {"role": "system", "content": "Classify the query."},
            {"role": "user", "content": query},
        ]
        self.enterContext(patch.object(intent, "get_client", return_value=self.client))
        self.complete = self.enterContext(patch.object(intent, "chat_completion"))
        self.span = Mock()
        self.enterContext(patch.object(intent, "observation", return_value=nullcontext(self.span)))

    def reply(self, content):
        self.complete.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def test_ambiguous_query_uses_structured_llm_response(self):
        self.reply('{"query_type":"keyword","retrieval_methods":["bm25"],"reason":"A named phrase","exact_match":true}')
        classification = intent.classify_query("retail")
        self.assertEqual(classification.retrieval_methods, ["bm25"])
        self.assertTrue(classification.exact_match)
        self.assertEqual(self.complete.call_args.kwargs["response_format"], {"type": "json_object"})
        self.assertTrue(self.complete.call_args.kwargs["prefer_ollama"])
        self.assertEqual(self.span.update.call_args.kwargs["output"]["query_type"], "keyword")

    def test_invalid_or_empty_model_reply_is_a_planning_error(self):
        for content in (None, "invalid JSON", '{"query_type":"unsupported"}'):
            with self.subTest(content=content), self.assertRaises(QueryPlanningError) as raised:
                self.reply(content)
                intent.classify_query("retail")
            self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_prompt_must_include_normalized_user_query(self):
        self.prompt.compile.side_effect = None
        self.prompt.compile.return_value = [
            {"role": "system", "content": "Classify the query."},
            {"role": "user", "content": "different"},
        ]
        with self.assertRaises(QueryPlanningError):
            intent.classify_query("retail")
        self.complete.assert_not_called()

    def test_explicit_source_choices_and_negation_are_deterministic(self):
        self.assertTrue(intent.is_document_source_request("use uploaded documents"))
        self.assertTrue(intent.is_database_source_request("from the database"))
        self.assertFalse(intent.is_database_source_request("without database"))
        self.assertEqual(set(intent.classify_query("compare competitors").retrieval_methods), {"sql", "semantic", "bm25"})
        self.complete.assert_not_called()
