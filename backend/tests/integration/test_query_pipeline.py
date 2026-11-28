from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch

from app.schema.retrieval import GeneratedAnswer, RetrievedEvidence, evidence_registry_key
from app.service.agents import react_supervisor
from app.service.query_budget import query_budget_until
from app.service.retrieval import query_pipeline
from app.service.retrieval.retrieval_planner import build_retrieval_plan


class QueryPipelineTests(TestCase):
    def setUp(self):
        self.query = "Compare retail pricing"
        self.report = RetrievedEvidence(text="Retail pricing", source="Internal report", metadata={}, node_id="node-1")
        self.extra = {"text": "Supplemental pricing", "source_name": "Second report", "node_id": "node-2"}
        self.external = RetrievedEvidence(text="Published pricing", source="External report", metadata={"evidence_origin": "MCP"})
        self.plan = build_retrieval_plan(self.query, selected_methods=["semantic"])
        self.answer = GeneratedAnswer(answer="Fixture answer", evidence_sufficient=True, citations=["S1"])
        self.supervisor = self.enterContext(patch.object(query_pipeline, "run_react_supervisor"))
        self.generate = self.enterContext(patch.object(query_pipeline, "generate_answer", return_value=self.answer))

    def supervisor_result(self, **overrides):
        self.supervisor.return_value = {
            "plan": self.plan,
            "evidence": [self.report],
            "specialist_evidence": [],
            "agent_findings": [],
            "supervisor_selected_tools": ["semantic"],
            "specialist_tasks": [],
            "delegation_reason": "Direct retrieval",
            **overrides,
        }

    def test_pipeline_deduplicates_specialist_evidence_and_rebinds_final_citations(self):
        local_key = evidence_registry_key(self.report)
        finding = {"cited_evidence_keys": ["missing", local_key, local_key]}
        serialized_original = {"text": self.report.text, "source_name": self.report.source, "node_id": self.report.node_id}
        self.supervisor_result(
            evidence=[self.report, self.external],
            specialist_evidence=[serialized_original, self.extra, self.extra],
            agent_findings=[finding],
            external_research_requested=True,
            external_research_status="available",
        )
        with query_budget_until(12345):
            result = query_pipeline.process_in_scope_query(
                query=self.query, user_id="owner", top_k=2, document_ids=["doc-1"],
                query_id="query-1", session_summary="Earlier context",
            )
        self.assertEqual(result.evidence, [self.report, self.external])
        self.assertEqual(result.generated_answer, self.answer)
        self.assertEqual(result.plan, self.plan)
        self.assertEqual(result.supervisor_selected_tools, ["semantic"])
        self.assertEqual(finding, {"cited_evidence_keys": ["missing", local_key, local_key]})
        synthesis_query, evidence = self.generate.call_args.args
        self.assertIn("1 lower-ranked", synthesis_query)
        self.assertEqual(evidence, [self.report, self.external])
        self.assertEqual(self.generate.call_args.kwargs["agent_findings"][0]["source_ids"], ["S1"])
        self.assertEqual(self.generate.call_args.kwargs["session_summary"], "Earlier context")
        self.assertEqual(self.generate.call_args.kwargs["query_id"], "query-1")
        self.assertEqual(self.supervisor.call_args.kwargs["request_deadline"], 12345)
        self.assertEqual(self.supervisor.call_args.kwargs["document_ids"], ["doc-1"])

    def test_requested_market_row_survives_the_final_evidence_limit(self):
        query = "Compare pricing from the market dataset and uploaded pricing report"
        row = RetrievedEvidence(
            text="Monthly price: $899", source="Market SQL", metadata={},
            retrieval_methods=["sql"], is_shared_market_data=True,
        )
        self.supervisor_result(
            plan=build_retrieval_plan(query, selected_methods=["sql", "semantic"]),
            evidence=[self.report, RetrievedEvidence(text="Other passage", source="Other", metadata={}), row],
        )
        result = query_pipeline.process_in_scope_query(query=query, user_id="owner", top_k=2)
        self.assertEqual(result.evidence, [row, self.report])
        self.assertIn("cite supporting market SQL rows", self.generate.call_args.args[0])

    def test_external_status_distinguishes_unavailable_unverified_and_empty(self):
        for status, expected in (
            ("unavailable", "external research was unavailable"),
            ("identity_unverified", "could not verify the identity"),
            ("available", "returned no source evidence"),
        ):
            with self.subTest(status=status):
                self.supervisor_result(external_research_requested=True, external_research_status=status)
                result = query_pipeline.process_in_scope_query(query=self.query, user_id="owner", top_k=5)
                self.assertEqual(result.evidence, [self.report])
                self.assertIn(expected, self.generate.call_args.args[0])
                self.assertIsNone(self.supervisor.call_args.kwargs["request_deadline"])
                self.assertEqual(self.supervisor.call_args.kwargs["document_ids"], [])

    def test_external_sources_can_exceed_the_internal_evidence_limit(self):
        other_external = RetrievedEvidence(text="More pricing", source="Another source", metadata={"evidence_origin": "MCP"})
        self.supervisor_result(evidence=[self.report, self.external, other_external])
        result = query_pipeline.process_in_scope_query(query=self.query, user_id="owner", top_k=1)
        self.assertEqual(result.evidence, [self.external, other_external])


class SupervisorFlowSmokeTests(TestCase):
    def test_hybrid_search_resolves_session_reference_and_reuses_results(self):
        row = RetrievedEvidence(text="Cedar sells analytics.", source="Market notes", metadata={},
                                retrieval_methods=["semantic", "bm25"])
        outputs = []

        class ScriptedAgent:
            def __init__(self, *, tools, **options):
                self.search = next(tool for tool in tools if tool.metadata.name == "hybrid_search_tool")

            async def run(self, **options):
                for _ in range(2):
                    outputs.append(self.search.call(decision_reason="", resolved_query="Cedar product details").content)
                return SimpleNamespace(response=SimpleNamespace(content="Evidence ready"))

        with (
            patch.object(react_supervisor, "_MarketLensReActAgent", ScriptedAgent),
            patch.object(react_supervisor, "max_react_iterations", 2),
            patch.object(react_supervisor, "get_llama_index_llm", return_value=SimpleNamespace()),
            patch.object(react_supervisor, "retrieve", return_value=(None, [row])) as retrieve,
            patch.object(react_supervisor, "observation", side_effect=lambda *a, **kw: nullcontext(Mock())),
        ):
            result = react_supervisor.run_react_supervisor(
                query="What does it sell?", plan=build_retrieval_plan("What does it sell?", selected_methods=["sql"]),
                user_id="owner", top_k=5, document_ids=["doc"], request_deadline=None, session_summary="Cedar",
            )
        retrieve.assert_called_once_with(query="Cedar product details", user_id="owner", top_k=5,
                                         selected_methods=["semantic", "bm25"], document_ids=["doc"])
        self.assertEqual(result["evidence"], [row])
        self.assertEqual(result["plan"].retrieval_methods, ["semantic", "bm25"])
        self.assertEqual(outputs[0], outputs[1])
        self.assertIn("Cedar sells analytics.", outputs[0])

    def test_specialist_findings_feed_next_tool_and_respect_action_budget(self):
        specialist_row = {"text": "Cedar costs $25.", "source_name": "Market report",
                          "retrieval_methods": ["semantic"], "source_references": ["Market report"]}
        pricing_finding = {"agent": "pricing_analysis", "finding": "Cedar costs $25.",
                           "status": "completed", "_retrieved_evidence": [specialist_row]}
        trends_finding = {"agent": "market_trends", "finding": "Demand rose.", "status": "partial"}
        observed = []

        class ScriptedAgent:
            def __init__(self, *, tools, **options):
                self.tools = {tool.metadata.name: tool for tool in tools}

            async def run(self, **options):
                for name in ("pricing_analysis_agent", "market_trends_agent", "tavily_search"):
                    kwargs = {"decision_reason": "", "objective": "Compare findings"}
                    if name == "tavily_search":
                        kwargs = {"decision_reason": "", "search_query": "Cedar"}
                    observed.append(self.tools[name].call(**kwargs).content)
                return SimpleNamespace(response=SimpleNamespace(content="Done"))

        with (
            patch.object(react_supervisor, "_MarketLensReActAgent", ScriptedAgent),
            patch.object(react_supervisor, "max_react_iterations", 2),
            patch.object(react_supervisor, "get_llama_index_llm", return_value=SimpleNamespace()),
            patch.object(react_supervisor, "run_pricing_analysis", return_value=pricing_finding) as pricing,
            patch.object(react_supervisor, "run_market_trends", return_value=trends_finding) as trends,
            patch.object(react_supervisor, "research_with_tavily") as search,
            patch.object(react_supervisor, "observation", side_effect=lambda *a, **kw: nullcontext(Mock())),
        ):
            result = react_supervisor.run_react_supervisor(
                query="Compare Cedar pricing", plan=build_retrieval_plan("Compare Cedar pricing", selected_methods=["sql"]),
                user_id="owner", top_k=5, document_ids=["doc-1"], request_deadline=None, session_summary="Retail focus",
            )
        self.assertEqual(result["supervisor_selected_tools"], ["pricing_analysis_agent", "market_trends_agent"])
        self.assertEqual(result["plan"].retrieval_methods, ["semantic"])
        self.assertEqual(result["evidence"][0].text, "Cedar costs $25.")
        self.assertEqual(result["specialist_evidence"][0]["source_name"], "Market report")
        self.assertEqual(pricing.call_args.kwargs["document_ids"], ["doc-1"])
        self.assertEqual(trends.call_args.kwargs["prior_findings"][0]["agent"], "pricing_analysis")
        self.assertEqual(trends.call_args.kwargs["initial_retrieval_methods"], ["semantic"])
        self.assertIn("limit", observed[-1].lower())
        search.assert_not_called()

    def test_supervisor_tools_share_sql_and_external_evidence_with_synthesis(self):
        sql_row = RetrievedEvidence(
            text="Company: Cedar; price: 25", source="Market dataset", metadata={"company_name": "Cedar"},
            retrieval_methods=["sql"], source_references=["competitors.price"],
        )
        public_row = RetrievedEvidence(
            text="Cedar announced a new price.", source="Public report",
            metadata={"evidence_origin": "MCP"}, source_references=["https://example.com/report"],
        )
        tools_seen = []

        class ScriptedAgent:
            def __init__(self, *, tools, **options):
                self.tools = {tool.metadata.name: tool for tool in tools}

            async def run(self, **options):
                tools_seen.append(self.tools["sql_search"].call(decision_reason="Find stored Cedar pricing."))
                tools_seen.append(self.tools["sql_search"].call(decision_reason="Reuse stored pricing."))
                tools_seen.append(self.tools["tavily_search"].call(
                    search_query="Cedar public pricing", decision_reason="Find current public pricing.",
                ))
                return SimpleNamespace(response=SimpleNamespace(content="Evidence ready"))

        provider = SimpleNamespace(_aclient=SimpleNamespace(close=AsyncMock()))
        answer = GeneratedAnswer(answer="Cedar has published pricing.", evidence_sufficient=True, citations=["S1", "S2"])
        with (
            patch.object(react_supervisor, "_MarketLensReActAgent", ScriptedAgent),
            patch.object(react_supervisor, "max_react_iterations", 3),
            patch.object(react_supervisor, "get_llama_index_llm", return_value=provider) as llm,
            patch.object(react_supervisor, "retrieve", return_value=(None, [sql_row])) as database,
            patch.object(react_supervisor, "research_with_tavily", return_value=([public_row], "completed")) as search,
            patch.object(query_pipeline, "generate_answer", return_value=answer) as synthesize,
            patch("app.observability.tracing.tracing_enabled", return_value=False),
        ):
            result = query_pipeline.process_in_scope_query(
                query="Compare Cedar pricing with recent public research", user_id="owner", top_k=5,
            )
        self.assertEqual(result.generated_answer, answer)
        self.assertEqual(result.evidence, [sql_row, public_row])
        self.assertEqual(result.supervisor_selected_tools, ["sql_search", "tavily_search"])
        self.assertEqual(len(tools_seen), 3)
        database.assert_called_once()
        self.assertEqual(database.call_args.kwargs["selected_methods"], ["sql"])
        self.assertEqual(database.call_args.kwargs["user_id"], "owner")
        self.assertEqual(search.call_args.kwargs["entities"], ["Cedar"])
        self.assertEqual(search.call_args.kwargs["internal_context"][0]["text"], sql_row.text)
        self.assertEqual(synthesize.call_args.args[1], [sql_row, public_row])
        self.assertEqual(llm.call_args.kwargs["prompt_name"], "react.supervisor")
        provider._aclient.close.assert_awaited_once_with()
