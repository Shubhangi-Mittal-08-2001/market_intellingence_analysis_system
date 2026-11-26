from unittest import TestCase
from unittest.mock import Mock, patch

from app.service.agents import competitor_intelligence_agent, market_trends_agent, pricing_analysis_agent


class SpecialistEntrypointTests(TestCase):
    def test_each_agent_reuses_its_graph_and_forwards_context(self):
        for name, module, run in (
            ("competitor_intelligence", competitor_intelligence_agent, competitor_intelligence_agent.run_competitor_intelligence),
            ("market_trends", market_trends_agent, market_trends_agent.run_market_trends),
            ("pricing_analysis", pricing_analysis_agent, pricing_analysis_agent.run_pricing_analysis),
        ):
            with self.subTest(name=name):
                module._get_workflow.cache_clear()
                self.addCleanup(module._get_workflow.cache_clear)
                graph = Mock()
                result = {"status": "completed"}
                fields = {
                    "task": {"agent": name, "objective": "Compare Cedar"},
                    "query": "Compare Cedar", "user_id": "owner", "top_k": 5,
                    "evidence": [], "prior_findings": [], "initial_retrieval_methods": ["sql"],
                    "request_deadline": 12, "document_ids": ["doc"], "session_summary": "Earlier notes",
                }
                with (
                    patch.object(module, "build_specialist_workflow", return_value=graph) as build,
                    patch.object(module, "run_specialist_workflow", return_value=result) as execute,
                ):
                    self.assertIs(run(**fields), result)
                    self.assertIs(run(**fields), result)
                    build.assert_called_once_with()
                    execute.assert_called_with(graph, focus=module._FOCUS, **fields)
                    different = "market_trends" if name != "market_trends" else "pricing_analysis"
                    with self.assertRaisesRegex(ValueError, "incompatible"):
                        run(**{**fields, "task": {"agent": different, "objective": "Compare Cedar"}})
                    self.assertEqual(execute.call_count, 2)
