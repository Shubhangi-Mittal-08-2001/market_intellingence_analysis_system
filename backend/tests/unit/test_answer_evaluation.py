import json
from unittest import TestCase
from unittest.mock import Mock, patch

from app.schema.retrieval import RetrievedEvidence
from app.service.evaluation import answer_evaluation_service as evaluator


class AnswerEvaluationTests(TestCase):
    def setUp(self):
        self.llm = Mock()
        self.enterContext(patch.object(evaluator, "get_llama_index_llm", return_value=self.llm))
        self.tracing = self.enterContext(patch.object(evaluator, "get_langfuse_client", return_value=None))
        self.evidence = [
            RetrievedEvidence(text="Demand rose in June.", source="June report", metadata={}),
            RetrievedEvidence(text="The report was published in July.", source="Archive", metadata={}),
        ]

    def judgment(self, claims=(), chunks=(), *, confidence=4):
        return json.dumps({
            "claims": list(claims),
            "chunk_judgments": [
                {"evidence_id": evidence_id, "relevant": relevant}
                for evidence_id, relevant in chunks
            ],
            "relevance": 5,
            "relevance_rationale": "Addresses the query.",
            "confidence": confidence,
            "confidence_rationale": "Limited to the supplied evidence.",
        })

    def test_scores_are_derived_from_validated_claim_and_chunk_labels(self):
        self.llm.complete.return_value = self.judgment(
            claims=[
                {"claim": "Demand rose.", "supporting_evidence_ids": ["S1", "S1"],
                 "supported": True, "reason": "Report confirms growth."},
                {"claim": "Demand doubled.", "evidence_ids": ["S9"],
                 "supported": True, "reason": "Reported by the judge."},
            ],
            chunks=[("S1", True), ("S2", False)],
        )
        result = evaluator.evaluate_final_answer("How did demand change?", "Demand rose.", self.evidence)
        self.assertEqual(result.faithfulness, 0.5)
        self.assertEqual(result.context_precision, 0.5)
        self.assertEqual(result.relevance, 1)
        self.assertEqual(result.confidence, 0.75)
        self.assertEqual(result.claim_judgments[0].evidence_ids, ["S1"])
        self.assertFalse(result.claim_judgments[1].supported)
        self.assertEqual(result.claim_judgments[1].evidence_ids, [])

    def test_missing_and_duplicate_chunk_judgments_make_precision_unavailable(self):
        for chunks in ([], [("S1", True)], [("S1", True), ("S1", True), ("S2", False)]):
            with self.subTest(chunks=chunks):
                self.llm.complete.return_value = self.judgment(chunks=chunks)
                result = evaluator.evaluate_final_answer("How did demand change?", "Unknown.", self.evidence)
                self.assertEqual(result.faithfulness_status, "not_applicable")
                self.assertEqual(result.context_precision_status, "unavailable")
                self.assertIsNone(result.context_precision)
                self.assertEqual(result.relevance_status, "scored")

    def test_empty_evidence_returns_not_applicable_precision(self):
        self.llm.complete.return_value = self.judgment()
        result = evaluator.evaluate_final_answer("How did demand change?", "Unknown.", [])
        self.assertEqual(result.faithfulness_status, "not_applicable")
        self.assertEqual(result.context_precision_status, "not_applicable")

    def test_provider_error_leaves_scores_unavailable(self):
        self.llm.complete.side_effect = TimeoutError("provider timed out")
        result = evaluator.evaluate_final_answer("How did demand change?", "Demand rose.", self.evidence)
        self.assertEqual(result.faithfulness_status, "unavailable")
        self.assertEqual(result.relevance_status, "unavailable")
        self.assertEqual(result.confidence_status, "unavailable")
        self.assertEqual(
            result.confidence_rationale, "The evaluator could not complete its assessment."
        )
        self.assertIn("human review", result.rationale)

    def test_score_publishing_uses_the_current_trace(self):
        client = self.tracing.return_value = Mock()
        client.get_current_trace_id.return_value = "trace-123"
        self.llm.complete.return_value = self.judgment()
        result = evaluator.evaluate_final_answer("How did demand change?", "Unknown.", [])
        self.assertEqual(result.langfuse_trace_id, "trace-123")
        scores = {call.kwargs["name"]: call.kwargs["value"] for call in client.create_score.call_args_list}
        self.assertEqual(scores, {"answer_relevance": 1.0, "llm_judge_confidence": 0.75})
        client.flush.assert_called_once_with()

    def test_batched_judge_merges_claim_support_and_uses_lowest_confidence(self):
        claim = {"claim": "Demand rose.", "supported": True, "reason": "The report states it."}
        second_claim = {"claim": "Demand was measured.", "supported": True, "reason": "Measured in July."}
        self.llm.complete.side_effect = [
            self.judgment(
                claims=[{**claim, "evidence_ids": ["S1"]}, {**second_claim, "supported": False}],
                chunks=[("S1", True)], confidence=5,
            ),
            self.judgment(
                claims=[{**claim, "evidence_ids": ["S2"]}, {**second_claim, "evidence_ids": ["S2"]}],
                chunks=[("S2", False)], confidence=3,
            ),
        ]
        with patch.object(evaluator, "_MAX_CONTEXT_CHARACTERS", 65):
            result = evaluator.evaluate_final_answer("How did demand change?", "Demand rose.", self.evidence)
        self.assertEqual(result.claim_judgments[0].evidence_ids, ["S1", "S2"])
        self.assertEqual(result.claim_judgments[1].evidence_ids, ["S2"])
        self.assertEqual(result.faithfulness, 1)
        self.assertEqual(result.context_precision, 0.5)
        self.assertEqual(result.confidence, 0.5)

    def test_batch_inventory_change_returns_unavailable_evaluation(self):
        self.llm.complete.side_effect = [
            self.judgment(chunks=[("S1", True)]),
            self.judgment(claims=[{"claim": "Added claim", "reason": "Fixture", "supported": False}],
                          chunks=[("S2", False)]),
        ]
        with patch.object(evaluator, "_MAX_CONTEXT_CHARACTERS", 65):
            result = evaluator.evaluate_final_answer("How did demand change?", "Demand rose.", self.evidence)
        self.assertEqual(result.faithfulness_status, "unavailable")
        self.assertEqual(self.llm.complete.call_count, 2)

    def test_score_publishing_handles_missing_trace_and_export_failure(self):
        from app.schema.evaluation import AnswerEvaluation

        client = self.tracing.return_value = Mock()
        evaluation = AnswerEvaluation(relevance=0.8)
        client.get_current_trace_id.return_value = None
        self.assertIsNone(evaluator.publish_evaluation_scores(evaluation))
        client.create_score.assert_not_called()
        client.get_current_trace_id.return_value = "trace"
        client.flush.side_effect = RuntimeError("export failed")
        with self.assertLogs(evaluator.logger, level="ERROR"):
            self.assertEqual(evaluator.publish_evaluation_scores(evaluation), "trace")
