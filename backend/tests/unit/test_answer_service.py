import json
from unittest import TestCase
from unittest.mock import Mock, patch

from app.schema.retrieval import RetrievedEvidence
from app.service.retrieval import answer_service


class AnswerServiceTests(TestCase):
    def test_citation_sanitization_expands_groups_and_reports_unknown_ids(self):
        evidence = RetrievedEvidence(text="Demand increased.", source="Report", metadata={})
        answer, valid, invalid = answer_service._sanitize_citations(
            "Demand increased [S1, S1, S2].", ["S3"], {"S1": evidence}
        )
        self.assertEqual(answer.split(), ["Demand", "increased", "[S1]", "."])
        self.assertEqual(valid, {"S1"})
        self.assertEqual(invalid, {"S2", "S3"})

    def test_user_answer_removes_internal_citations_and_boilerplate(self):
        answer = answer_service._prepare_user_answer(
            "# Market demand\nDemand increased [S1].\nEvidence limitation: Internal assessment."
        )
        self.assertEqual(answer.split(), ["Market", "demand", "Demand", "increased", "."])

    def test_fallback_excludes_evidence_without_source_references(self):
        result = answer_service._evidence_excerpt_fallback(
            [RetrievedEvidence(text="Internal note.", source="Notes", metadata={})],
            "Provider timed out.",
        )
        self.assertFalse(result.evidence_sufficient)
        self.assertEqual(result.citations, [])
        self.assertIn("No source excerpts are available.", result.answer)
        self.assertEqual(result.quality.evidence_gaps, ["Provider timed out."])

    def test_transient_provider_failure_retries_once(self):
        error = RuntimeError("temporarily unavailable")
        error.status_code = 503
        engine = Mock()
        engine.query.side_effect = [error, "answer"]
        with (
            patch.object(answer_service, "remaining_seconds", return_value=None),
            patch.object(answer_service, "sleep") as sleep,
        ):
            result = answer_service._query_with_transient_retry(engine, "Demand?", stage="test")
        self.assertEqual(result, "answer")
        self.assertEqual([call.args for call in engine.query.call_args_list], [("Demand?",), ("Demand?",)])
        sleep.assert_called_once_with(0.5)

    def test_retry_is_skipped_for_permanent_failure_or_exhausted_budget(self):
        for status, seconds in ((400, None), (503, 0)):
            with self.subTest(status=status, seconds=seconds):
                error = RuntimeError("provider failure")
                error.status_code = status
                engine = Mock()
                engine.query.side_effect = error
                with (
                    patch.object(answer_service, "remaining_seconds", return_value=seconds),
                    patch.object(answer_service, "sleep") as sleep,
                    self.assertRaises(RuntimeError) as raised,
                ):
                    answer_service._query_with_transient_retry(engine, "Demand?", stage="test")
                self.assertIs(raised.exception, error)
                engine.query.assert_called_once_with("Demand?")
                sleep.assert_not_called()


class AnswerGenerationTests(TestCase):
    def setUp(self):
        self.query = "How did demand change?"
        self.evidence = RetrievedEvidence(
            text="Demand increased in June.", source="Market report", metadata={},
            source_references=["Market report"],
        )
        self.engine = Mock()
        self.template = self.enterContext(patch.object(answer_service, "_load_answer_prompt"))
        self.enterContext(patch.object(answer_service, "get_llama_index_llm"))
        self.enterContext(
            patch.object(answer_service.RetrieverQueryEngine, "from_args", return_value=self.engine)
        )
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))

    def draft(self, answer, citations=("S1",)):
        return json.dumps({
            "answer": answer, "citations": list(citations),
            "quality": dict.fromkeys(
                ("relevance", "completeness", "evidence_sufficiency", "source_traceability", "output_quality"), True
            ),
        })

    def test_no_evidence_skips_provider_setup(self):
        result = answer_service.generate_answer(self.query, [])
        self.assertFalse(result.evidence_sufficient)
        self.assertEqual(result.citations, [])
        self.assertIn("No source evidence was retrieved.", result.quality.evidence_gaps)
        self.template.assert_not_called()
        self.engine.query.assert_not_called()

    def test_cited_answer_keeps_validation_draft_and_removes_labels_from_user_text(self):
        draft = "Demand increased [S1]."
        self.engine.query.return_value = self.draft(draft)
        result = answer_service.generate_answer(self.query, [self.evidence], session_summary="Prior market context")
        self.assertTrue(result.evidence_sufficient)
        self.assertEqual(result.citations, ["S1"])
        self.assertEqual(result.validation_answer, draft)
        self.assertNotIn("[S1]", result.answer)
        self.assertIn("Prior session context", self.engine.query.call_args.args[0])
        self.template.assert_called_once_with("ANSWER_GENERATION_PROMPT")

    def test_document_summary_selects_its_own_prompt(self):
        self.engine.query.return_value = self.draft("Demand increased [S1].")
        answer_service.generate_answer("Summarize my uploaded documents", [self.evidence])
        self.template.assert_called_once_with("DOCUMENT_SUMMARY_PROMPT")

    def test_unknown_and_unreferenced_citations_make_evidence_insufficient(self):
        for text, references, expected in (
            ("Demand increased [S1] [S9].", ["Market report"], "unknown citation IDs"),
            ("Demand increased [S1].", [], "no source references"),
            ("Demand increased.", ["Market report"], "No source ID was attached"),
        ):
            with self.subTest(text=text, references=references):
                self.evidence.source_references = references
                self.engine.query.return_value = self.draft(text)
                result = answer_service.generate_answer(self.query, [self.evidence])
                self.assertFalse(result.evidence_sufficient)
                self.assertFalse(result.quality.source_traceability)
                self.assertTrue(any(expected in gap for gap in result.quality.evidence_gaps))

    def test_repair_is_accepted_only_when_it_resolves_the_gap_with_valid_evidence(self):
        original = "Demand increased [S1].\nReported because"
        for repair, accepted in (
            (self.draft("Demand increased in June [S1]."), True),
            (self.draft("Demand increased in June [S9].", ["S9"]), False),
            ("invalid provider JSON", False),
        ):
            with self.subTest(repair=repair):
                self.engine.query.reset_mock()
                self.engine.query.side_effect = [self.draft(original), repair]
                result = answer_service.generate_answer(self.query, [self.evidence])
                self.assertEqual(self.engine.query.call_count, 2)
                self.assertIn("Mandatory coverage repair", self.engine.query.call_args.args[0])
                self.assertEqual(result.quality.completeness, accepted)
                self.assertEqual(result.quality.output_quality, accepted)
                self.assertEqual(result.validation_answer == original, not accepted)

    def test_repair_is_skipped_when_budget_is_too_low(self):
        self.engine.query.return_value = self.draft("Demand increased [S1].\nReported because")
        with patch.object(answer_service, "remaining_seconds", return_value=0):
            result = answer_service.generate_answer(self.query, [self.evidence])
        self.engine.query.assert_called_once()
        self.assertFalse(result.quality.output_quality)

    def test_provider_timeout_and_invalid_output_fall_back_to_source_excerpts(self):
        for failure, expected in (
            (TimeoutError("provider failure"), "timed out"),
            ("unstructured output", "failed before"),
        ):
            with self.subTest(failure=failure):
                self.engine.query.side_effect = [failure]
                result = answer_service.generate_answer(self.query, [self.evidence])
                self.assertFalse(result.evidence_sufficient)
                self.assertEqual(result.citations, ["S1"])
                self.assertIn(self.evidence.text, result.answer)
                self.assertIn(expected, result.excerpt_fallback_reason)
