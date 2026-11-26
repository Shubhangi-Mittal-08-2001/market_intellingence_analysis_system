import json
from types import SimpleNamespace
from unittest import TestCase

from app.service.mcp import tavily_client as tavily


class TavilyResultsTests(TestCase):
    def text_result(self, text):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])

    def test_structured_payload_discards_invalid_rows_and_preserves_raw_content(self):
        result = SimpleNamespace(structured_content={"results": [
            None, {"title": "Missing URL"},
            {"url": "https://example.com/report", "title": "Demand", "raw_content": "Demand grew."},
        ]})
        row, = tavily._parse_tool_results(result)
        self.assertEqual(row["content"], "Demand grew.")
        self.assertEqual(row["title"], "Demand")
        self.assertEqual(row["publisher"], "unavailable")

    def test_tool_accepts_json_text_and_labeled_prose(self):
        row, = tavily._parse_tool_results(self.text_result(json.dumps({
            "results": [{"url": "https://example.com/report", "content": "Forecast"}],
        })))
        self.assertEqual(row["content"], "Forecast")
        results = tavily._parse_tool_results(self.text_result(
            "Title: First\nURL: https://example.com/report\nContent: Summary\n"
            "Raw Content: Detailed report\nFavicon: ignored\n"
            "Title: Second\nURL: https://example.org/report\nContent: Excerpt"
        ))
        self.assertEqual([(row["title"], row["content"]) for row in results], [
            ("First", "Detailed report"), ("Second", "Excerpt"),
        ])

    def test_prioritization_keeps_best_duplicate_and_ranks_government_first(self):
        stale = {"url": "https://example.com/report", "publisher_type": "other", "candidate_index": 0}
        best = {**stale, "publisher_type": "official_primary_source", "identity_match_status": "matched"}
        government = {"url": "https://agency.gov.uk/report", "publisher_type": "unknown"}
        unmatched = {"url": "https://example.org/report", "publisher_type": "official_primary_source"}
        self.assertEqual(tavily._prioritize_sources([stale, unmatched, best, government]), [
            government, best, unmatched,
        ])

    def test_evidence_uses_extracted_content_then_excerpt_then_source_metadata(self):
        result = {"url": "https://example.com/report", "title": "Demand", "publisher": "Publisher",
                  "published_date": "2025-01-01", "content": "Snippet"}
        evidence = tavily._evidence_from_result(result, {"title": "Full report", "content": " Full text "})
        self.assertEqual(evidence.text, "Full text")
        self.assertEqual(evidence.metadata["title"], "Full report")
        self.assertEqual(evidence.metadata["extraction_status"], "extracted")
        self.assertEqual(evidence.source, "Publisher")
        self.assertEqual(evidence.source_references, [result["url"]])
        evidence = tavily._evidence_from_result(result, None)
        self.assertEqual(evidence.text, "Snippet")
        self.assertEqual(evidence.metadata["extraction_status"], "search_excerpt_only")
        evidence = tavily._evidence_from_result({**result, "content": ""}, None)
        self.assertIn("returned no page excerpt", evidence.text)
        self.assertIn(result["url"], evidence.text)

    def test_tool_schema_requires_advertised_argument(self):
        for schema, message in (
            ({}, "does not expose"),
            ({"tavily_search": {"properties": {"query": {}}, "required": []}}, "incompatible"),
        ):
            with self.subTest(schema=schema), self.assertRaisesRegex(RuntimeError, message):
                tavily._validate_tool_schema(schema, tool_name="tavily_search", required_argument="query")
        tavily._validate_tool_schema(
            {"tavily_search": {"properties": {"query": {"type": "string"}}, "required": ["query"]}},
            tool_name="tavily_search", required_argument="query",
        )
