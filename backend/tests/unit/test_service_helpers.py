from unittest import TestCase
from unittest.mock import Mock, patch

from app.schema.evaluation import ANSWER_EVALUATOR_VERSION
from app.service import query_budget
from app.service.evaluation.calibration_service import build_evaluation_calibration_report
from app.service.ingestion.semantic_chunking import SemanticChunker
from app.service.ingestion.table_extraction import find_markdown_tables, remove_markdown_tables
from app.service.plain_text import to_plain_text


class QueryBudgetTests(TestCase):
    def test_nested_budget_restores_outer_budget_after_exception(self):
        with patch.object(query_budget, "monotonic", return_value=10):
            self.assertIsNone(query_budget.remaining_seconds())
            self.assertEqual(query_budget.request_timeout(20), 20)
            with query_budget.query_budget(5) as outer:
                self.assertEqual(query_budget.remaining_seconds(), 5)
                self.assertEqual(query_budget.request_timeout(9), 5)
                self.assertEqual(query_budget.request_timeout(3), 3)
                with self.assertRaises(query_budget.QueryBudgetExceeded):
                    with query_budget.query_budget_until(10):
                        self.assertEqual(query_budget.remaining_seconds(), 0)
                        query_budget.request_timeout(3, stage="test")
                self.assertIs(query_budget.current_query_budget(), outer)
        self.assertIsNone(query_budget.current_query_budget())

    def test_database_timeout_uses_budget_and_minimum(self):
        connection = Mock()
        query_budget.set_local_statement_timeout(connection, 2)
        connection.exec_driver_sql.assert_called_once_with("SET LOCAL statement_timeout = '2000ms'")
        with patch.object(query_budget, "monotonic", return_value=10):
            for deadline, milliseconds in ((11.5, 1500), (9, 100)):
                with self.subTest(deadline=deadline), query_budget.query_budget_until(deadline):
                    connection.reset_mock()
                    query_budget.set_local_statement_timeout(connection, 2)
                    connection.exec_driver_sql.assert_called_once_with(
                        f"SET LOCAL statement_timeout = '{milliseconds}ms'"
                    )


class DocumentTextTests(TestCase):
    def test_extract_and_remove_multiple_markdown_tables(self):
        first = "| Segment | Share |\n| --- | ---: |\n| Retail | 30% |"
        second = "| Date | Price |\n| --- | --- |\n| May | 50 |"
        markdown = f"Overview\n{first}\nDiscussion\n{second}\nConclusion"
        tables = find_markdown_tables(markdown)
        self.assertEqual([block for _, _, block in tables], [first, second])
        for start, end, block in tables:
            self.assertEqual(markdown[start:end], block)
        self.assertEqual(remove_markdown_tables(markdown, tables).split(), ["Overview", "Discussion", "Conclusion"])
        self.assertEqual(find_markdown_tables("| row | without separator |"), [])

    def test_table_removal_detects_inconsistent_extraction(self):
        for table in ("", "| missing |"):
            with self.subTest(table=table), self.assertRaises(ValueError):
                remove_markdown_tables("Overview", [(0, 0, table)])

    def test_markdown_section_paths_keep_fenced_headings_in_content(self):
        sections = SemanticChunker._split_markdown_sections(
            "Intro\n# Market\nTotal demand\n## Pricing\n```\n# Sample\n```\n# Supply\nEvidence"
        )
        self.assertEqual(sections, [
            (None, "Intro\n"),
            ("Market", "Total demand\n"),
            ("Market > Pricing", "```\n# Sample\n```\n"),
            ("Supply", "Evidence"),
        ])

    def test_plain_text_preserves_readable_content(self):
        markdown = (
            "# Pricing\n\n> **Retail** price\n---\n"
            "| Tier | Price |\n| --- | --- |\n| A | 50 |\n"
            "- [Report](https://example.com)\n```\n`flat fee`\n```\nIt\x02s _current_."
        )
        self.assertEqual(
            to_plain_text(markdown),
            "Pricing\n\nRetail price\nTier; Price\nA; 50\nReport (https://example.com)\nflat fee\nIt's current.",
        )
        self.assertEqual(to_plain_text(None), "")


class CalibrationTests(TestCase):
    def test_calibration_ignores_invalid_labels_and_previous_versions(self):
        samples = [
            {
                "automated": {"evaluator_version": ANSWER_EVALUATOR_VERSION, "faithfulness": 0.8,
                              "relevance": 0.25, "context_precision": 2, "confidence": 0.8},
                "human": {"faithfulness": 1, "relevance": True, "context_precision": 1,
                          "evaluator_correct": True},
            },
            {
                "automated": {"evaluator_version": ANSWER_EVALUATOR_VERSION, "faithfulness": 0.5,
                              "relevance": 0.5, "confidence": 0.1},
                "human": {"faithfulness": 0, "relevance": 0.75, "evaluator_correct": False},
            },
            {"automated": {"evaluator_version": "legacy", "faithfulness": 1}},
            {"automated": [], "human": None},
        ]
        report = build_evaluation_calibration_report(samples)
        self.assertEqual(report.reviewed_query_count, 2)
        self.assertEqual(report.faithfulness.sample_count, 2)
        self.assertAlmostEqual(report.faithfulness.mean_absolute_error, 0.35)
        self.assertEqual(report.relevance.sample_count, 1)
        self.assertAlmostEqual(report.relevance.mean_absolute_error, 0.25)
        self.assertIsNone(report.context_precision.mean_absolute_error)
        self.assertEqual(report.confidence_sample_count, 2)
        self.assertAlmostEqual(report.confidence_brier_score, 0.025)
        self.assertAlmostEqual(report.confidence_expected_calibration_error, 0.15)

    def test_empty_calibration_has_no_scores(self):
        report = build_evaluation_calibration_report([])
        self.assertEqual(report.reviewed_query_count, 0)
        self.assertEqual(report.confidence_sample_count, 0)
        self.assertIsNone(report.confidence_brier_score)
        self.assertIsNone(report.confidence_expected_calibration_error)
