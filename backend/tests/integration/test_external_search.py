from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, MagicMock, patch

from app.service.mcp import tavily_client


class ExternalSearchTests(TestCase):
    def setUp(self):
        self.search_url = "https://agency.gov.uk/report"
        self.client = MagicMock()
        self.client.__aenter__.return_value = self.client
        self.client.list_tools = AsyncMock(return_value=SimpleNamespace(tools=[
            self.tool("tavily_search", "query"), self.tool("tavily_extract", "urls"),
        ]))
        self.client.call_tool = AsyncMock()
        self.enterContext(patch.object(tavily_client, "Client", return_value=self.client))
        self.http = self.enterContext(patch.object(tavily_client.httpx2, "AsyncClient"))
        self.transport = self.enterContext(patch.object(tavily_client, "streamable_http_client"))
        self.enterContext(patch.object(tavily_client, "tavily_api_key", "fixture-token"))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))

    def tool(self, name, argument):
        return SimpleNamespace(name=name, input_schema={
            "properties": {argument: {}}, "required": [argument],
        })

    def reply(self, rows=(), *, error=False):
        return SimpleNamespace(is_error=error, structured_content={"results": list(rows)}, content=[])

    def research(self):
        return tavily_client.research_with_tavily(
            query="Cedar pricing", industry_query=None, entities=["Cedar"],
            user_query="Cedar pricing", internal_context=[],
        )

    def test_search_discovers_tools_extracts_unique_urls_and_builds_evidence(self):
        source = {"url": self.search_url, "title": "Public report", "content": "Search summary"}
        self.client.call_tool.side_effect = [
            self.reply([source, source]), self.reply([{**source, "content": "Extracted report"}]),
        ]
        evidence, status = self.research()
        self.assertEqual(status, "completed")
        result, = evidence
        self.assertEqual(result.text, "Extracted report")
        self.assertEqual(result.metadata["extraction_status"], "extracted")
        self.assertEqual(result.metadata["publisher_type"], "government_or_regulator")
        self.client.list_tools.assert_awaited_once()
        search, extract = self.client.call_tool.await_args_list
        self.assertEqual(search.args[0], "tavily_search")
        self.assertIn("Cedar pricing", search.args[1]["query"])
        self.assertEqual(extract.args[0], "tavily_extract")
        self.assertEqual(extract.args[1]["urls"], [self.search_url])
        self.assertEqual(self.http.call_args.kwargs["headers"], {"Authorization": "Bearer fixture-token"})

    def test_extraction_failure_preserves_search_excerpt(self):
        self.client.call_tool.side_effect = [
            self.reply([{"url": self.search_url, "content": "Usable excerpt"}]), TimeoutError(),
        ]
        evidence, status = self.research()
        self.assertEqual(status, "completed")
        result, = evidence
        self.assertEqual(result.text, "Usable excerpt")
        self.assertEqual(result.metadata["extraction_status"], "search_excerpt_only")

    def test_empty_result_and_failed_search_have_distinct_statuses(self):
        for error, expected in ((False, "completed"), (True, "unavailable")):
            with self.subTest(error=error):
                self.client.call_tool.reset_mock()
                self.client.call_tool.return_value = self.reply(error=error)
                self.assertEqual(self.research(), ([], expected))
                self.client.call_tool.assert_awaited_once()

    def test_missing_key_and_tool_schema_stop_before_calls(self):
        with patch.object(tavily_client, "tavily_api_key", ""):
            self.assertEqual(self.research(), ([], "unavailable"))
        self.http.assert_not_called()
        self.client.list_tools.return_value = SimpleNamespace(tools=[self.tool("tavily_search", "query")])
        self.assertEqual(self.research(), ([], "unavailable"))
        self.client.call_tool.assert_not_awaited()
