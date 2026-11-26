import json
from unittest import TestCase
from unittest.mock import Mock, patch

from app.schema.retrieval import RetrievedEvidence
from app.service.retrieval import answer_service as answers


class AnswerContextTests(TestCase):
    def test_wrapped_parenthetical_citations_are_joined_without_merging_other_lines(self):
        draft = "Market findings\nDemand rose (reported in June\n based on [S1])\nSupply was stable.\nNotes (pending"
        self.assertEqual(
            answers._join_unclosed_parenthetical_lines(draft),
            "Market findings\nDemand rose (reported in June based on [S1])\nSupply was stable.\nNotes (pending",
        )

    def test_valid_prompt_delegates_rendering_to_llamaindex(self):
        client = Mock()
        managed = client.get_prompt.return_value
        managed.compile.return_value = [
            {"role": "system", "content": "Ground the response in evidence."},
            {"role": "user", "content": "Evidence: {context_str}\nQuestion: {query_str}"},
        ]
        with patch.object(answers, "get_client", return_value=client):
            prompt = answers._load_answer_prompt("ANSWER_GENERATION_PROMPT")
        messages = prompt.format_messages(context_str="Market report", query_str="What changed?")
        self.assertEqual(messages[0].content, "Ground the response in evidence.")
        self.assertEqual(messages[1].content, "Evidence: Market report\nQuestion: What changed?")
        client.get_prompt.assert_called_once_with(name="ANSWER_GENERATION_PROMPT", type="chat", label="production")

    def test_prompt_requires_both_variables_and_wraps_provider_errors(self):
        client = Mock()
        with patch.object(answers, "get_client", return_value=client):
            for messages in (
                [], [{"role": "system", "content": "Instructions"}, {"role": "user", "content": "{query_str}"}],
            ):
                with self.subTest(messages=messages), self.assertRaises(RuntimeError) as raised:
                    client.get_prompt.return_value.compile.return_value = messages
                    answers._load_answer_prompt("FIXTURE")
                self.assertIsInstance(raised.exception.__cause__, ValueError)
            client.get_prompt.side_effect = TimeoutError
            with self.assertRaisesRegex(RuntimeError, "FIXTURE is unavailable") as raised:
                answers._load_answer_prompt("FIXTURE")
            self.assertIsInstance(raised.exception.__cause__, TimeoutError)

    def test_evidence_retriever_marks_source_types_and_preserves_citation_order(self):
        records = [
            ({"tables": ["competitors"], "record_primary_keys": {"id": 3}}, "Structured SQL"),
            ({"evidence_origin": "MCP", "entity_identity_match_status": "unverified"}, "External source-reported"),
            ({"content_type": "image_caption", "page_number": 4}, "AI-generated image caption"),
            ({"content_type": "table_summary"}, "AI-generated table summary"),
        ]
        evidence = [RetrievedEvidence(text="Fixture", source="Report", metadata=metadata, source_references=["Report"])
                    for metadata, _ in records]
        retriever = answers._AnswerEvidenceRetriever(list(enumerate(evidence, 1)))
        nodes = retriever.retrieve("What changed?")
        parsed = [json.loads(item.node.text) for item in nodes]
        self.assertEqual([value["id"] for value in parsed], ["S1", "S2", "S3", "S4"])
        for value, (_, kind) in zip(parsed, records, strict=True):
            self.assertIn(kind, value["kind"])
            self.assertEqual(value["source_references"], ["Report"])
        self.assertEqual(parsed[0]["record_keys"], {"id": 3})
        self.assertEqual(parsed[2]["page"], 4)

    def test_specialist_notes_flag_partial_findings_without_citing_them_as_sources(self):
        findings = [
            {"agent": "pricing", "finding": "Retail pricing is unavailable.", "source_ids": ["S1"],
             "status": "partial", "evidence_gaps": ["No posted price"]},
            {"agent": "trends", "status": "partial"},
            {"agent": "competitors", "finding": "No validated finding was produced."},
        ]
        prompt = answers._append_agent_findings("Query", findings)
        self.assertIn("AI-generated analysis", prompt)
        self.assertIn("Agent-identified gaps: No posted price", prompt)
        self.assertIn("S1", prompt)
        self.assertNotIn("No validated finding was produced.", prompt)
        self.assertEqual(answers._agent_quality_gaps(findings), [
            "pricing: No posted price", "trends did not produce an answerable finding.",
        ])

    def test_source_limitations_are_deduplicated_and_scoped_to_cited_documents(self):
        evidence = [
            RetrievedEvidence(text="Report text", source="A", document_id="one",
                              metadata={"data_quality_flags": "Archived observations"}),
            RetrievedEvidence(text="Another page", source="A", document_id="one",
                              metadata={"data_quality_flags": ["Archived observations", "Small sample"]}),
            RetrievedEvidence(text="Other report", source="B", document_id="two",
                              metadata={"data_quality_flags": ["Unrelated"]}),
        ]
        result, citations = answers._preserve_source_disclaimers("Findings [S1].", ["S1"], evidence)
        self.assertEqual(citations, ["S1", "S2"])
        self.assertEqual(result.count("Archived observations"), 1)
        self.assertIn("Source disclaimer [S2]: Data quality limitation: Small sample", result)
        self.assertNotIn("Unrelated", result)
