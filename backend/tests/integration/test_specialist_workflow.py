import json
from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch

from app.schema.retrieval import RetrievedEvidence
from app.service.agents import specialist_workflow as workflow
from app.service.retrieval.retrieval_planner import build_retrieval_plan


class SpecialistWorkflowTests(TestCase):
    def setUp(self):
        self.query = "Compare Cedar pricing."
        self.shared = RetrievedEvidence(
            text="Cedar sells a product.", source="Market database",
            metadata={"company_name": "Cedar", "evidence_origin": "SQL"},
            retrieval_methods=["sql"], source_references=["competitors"],
        )
        self.retrieved = RetrievedEvidence(
            text="Cedar costs $25.", source="Market report",
            metadata={"user_id": "owner", "_internal": True}, source_references=["Market report"],
            retrieval_methods=["semantic"],
        )
        self.external = RetrievedEvidence(
            text="Cedar publicly lists $25.", source="Public report",
            metadata={"evidence_origin": "MCP"}, source_references=["https://example.com/report"],
        )
        self.complete = self.enterContext(patch.object(workflow, "complete_specialist"))
        self.retrieve = self.enterContext(patch.object(workflow, "retrieve", return_value=(
            build_retrieval_plan(self.query, selected_methods=["semantic"]), [self.shared, self.retrieved],
        )))
        self.search = self.enterContext(patch.object(workflow, "research_with_tavily", return_value=([self.external], "completed")))
        self.check_spans = []

        def trace(name, **kwargs):
            span = Mock()
            if name == "specialist.check_refine":
                self.check_spans.append(span)
            return nullcontext(span)

        self.enterContext(patch.object(workflow, "observation", side_effect=trace))
        self.enterContext(patch.object(workflow, "max_refinement_attempts", 1))
        self.graph = workflow.build_specialist_workflow()

    def draft(self, finding, *ids):
        return json.dumps({"finding": finding, "evidence_ids": ids})

    def review(self, score, reasons=()):
        return json.dumps({
            "answer_complete": score, "answer_relevant": score, "answer_faithful": score,
            "refinement_reasons": list(reasons),
        })

    def run_graph(self, evidence=None):
        return workflow.run_specialist_workflow(
            self.graph, focus="Pricing analysis",
            task={"agent": "pricing_analysis", "objective": "Verify Cedar's listed price"},
            query=self.query, user_id="owner", top_k=4, document_ids=["doc-1"],
            evidence=[self.shared] if evidence is None else evidence, initial_retrieval_methods=["sql"],
            prior_findings=[{"agent": "market_trends", "finding": "Cedar serves retail."}],
            session_summary="Earlier research concerned retail.",
        )

    def test_planned_internal_and_external_sources_are_cited_and_exported(self):
        self.complete.side_effect = [
            json.dumps({"context_sufficient": False, "retrieval_methods": ["semantic"],
                        "external_search_needed": True, "external_search_query": "Cedar public price"}),
            self.draft("Cedar costs $25.", self.retrieved.evidence_id, self.external.evidence_id),
            self.review(1),
        ]
        result = self.run_graph()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["source_references"], ["Market report", "https://example.com/report"])
        self.assertEqual(result["cited_evidence_keys"], [self.retrieved.evidence_id, self.external.evidence_id])
        self.assertEqual(result["external_research_status"], "completed")
        self.assertEqual([row["source_name"] for row in result["_retrieved_evidence"]], ["Market report", "Public report"])
        self.assertNotIn("user_id", result["_retrieved_evidence"][0]["metadata"])
        self.assertNotIn("_internal", result["_retrieved_evidence"][0]["metadata"])
        self.assertEqual(self.search.call_args.kwargs["entities"], ["Cedar"])
        self.assertEqual(self.retrieve.call_args.kwargs["excluded_methods"], {"sql"})
        self.assertEqual(self.retrieve.call_args.kwargs["document_ids"], ["doc-1"])

    def test_failed_score_refines_once_and_preserves_best_cited_draft(self):
        plan = '{"context_sufficient":true}'
        self.complete.side_effect = [
            plan, self.draft("Cedar has pricing.", self.shared.evidence_id), self.review(0.1, ["Explain the claim"]),
            plan, self.draft("The exact Cedar price is unavailable.", self.shared.evidence_id), self.review(1),
        ]
        result = self.run_graph()
        self.assertEqual(result["refinement_count"], 1)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["finding"], "The exact Cedar price is unavailable.")
        self.assertEqual(len(result["check_history"]), 2)
        first, second = [span.update.call_args.kwargs["output"] for span in self.check_spans]
        self.assertEqual(first["scores"]["answer_faithful"], 0.1)
        self.assertGreater(first["thresholds"]["answer_faithful"], 0.1)
        self.assertEqual(first["refinement_decision"], "refine")
        self.assertEqual(first["refinement_reason"], "scores_below_threshold")
        self.assertIn("Explain the claim", first["evidence_gaps"])
        self.assertEqual(second["attempt"], 2)
        self.assertEqual(second["scores"]["answer_faithful"], 1)
        self.assertEqual(second["refinement_decision"], "finalize")
        self.assertIn("Explain the claim", self.complete.call_args_list[3].args[1])
        self.retrieve.assert_not_called()
        self.search.assert_not_called()

    def test_failed_retrieval_and_unavailable_judge_produce_partial_result(self):
        self.retrieve.side_effect = RuntimeError("database unavailable")
        self.search.side_effect = TimeoutError("search unavailable")
        self.complete.side_effect = [
            '{"context_sufficient":false,"retrieval_methods":["semantic"],"external_search_needed":true}',
            "invalid draft",
            TimeoutError("judge unavailable"),
        ]
        result = self.run_graph([])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["quality_status"], "failed")
        self.assertEqual(result["external_research_status"], "unavailable")
        self.assertEqual(result["cited_evidence_keys"], [])
        self.assertTrue(any("retrieval failed" in action for action in result["actions"]))
