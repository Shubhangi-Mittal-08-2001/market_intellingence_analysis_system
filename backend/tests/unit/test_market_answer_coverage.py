from unittest import TestCase

from app.schema.retrieval import RetrievedEvidence
from app.service.retrieval import answer_service as answers


class MarketAnswerCoverageTests(TestCase):
    def setUp(self):
        self.query = "Rank 3 market segments for market entry and compare 3 competitors by market segment and funding stage"
        cedar = RetrievedEvidence(
            text="company_name: Cedar; market_segment: Retail; product_name: Cedar Pro; "
                 "pricing_model: Subscription; pricing_tier: Pro; monthly_price_usd: 1200; "
                 "estimated_market_share: 12%; funding_stage: Series B",
            source="Market dataset", metadata={},
        )
        juniper = RetrievedEvidence(
            text="company_name: Juniper; market_segment: Wholesale; funding_stage: unavailable",
            source="Market dataset", metadata={},
        )
        self.plan = answers._market_entry_coverage_plan(self.query, [cedar, cedar, juniper])

    def test_plan_tracks_entities_and_deduplicates_pricing_by_value(self):
        self.assertTrue(self.plan["segments_requested"])
        self.assertTrue(self.plan["competitors_requested"])
        self.assertEqual(self.plan["segments"], ["Retail", "Wholesale"])
        self.assertEqual(self.plan["competitors"], ["Cedar", "Juniper"])
        pricing, = self.plan["competitor_pricing_records"]["Cedar"]
        self.assertEqual(pricing["monthly_price_usd"], "1200")
        self.assertEqual(pricing["evidence_id"], "S1")
        self.assertEqual(self.plan["competitor_pricing_records"]["Juniper"], [])
        self.assertEqual(self.plan["segment_competitors"], {"Retail": ["Cedar"], "Wholesale": ["Juniper"]})
        prompt = answers._format_market_entry_coverage_plan(self.plan)
        for value in ("Retail", "Wholesale", "Cedar", "Juniper", "1200", "Series B"):
            self.assertIn(value, prompt)

    def test_missing_entities_and_inconsistent_ranks_are_reported(self):
        gaps = answers._market_entry_coverage_gaps(
            "Retail Rank: 1\nRetail Strongest incumbent: Pine\nCedar Positioning: Retail", self.plan
        )
        for reason in (
            "omitted retrieved market segment coverage for: Wholesale",
            "omitted retrieved competitor coverage for: Juniper",
            "rankings are incomplete or inconsistent",
            "does not identify an evidence-backed strongest incumbent",
            "lacks consistent comparison fields",
        ):
            self.assertTrue(any(reason in gap for gap in gaps), (reason, gaps))

    def test_wrong_prices_and_unknown_fields_are_reported(self):
        draft = (
            "Cedar Positioning: Retail\n"
            "Cedar Pricing model: One-time\n"
            "Cedar Pricing tier: Basic\n"
            "Cedar Monthly price (USD): 120\n"
            "Cedar Company-level market share: 5%\n"
            "Cedar Funding stage: Series A\n"
            "Juniper Positioning: Wholesale\nJuniper Monthly price (USD): 100\n"
        )
        gaps = answers._market_entry_coverage_gaps(draft, self.plan)
        for reason in (
            "omits retrieved monthly_price_usd value(s): 1200",
            "omits retrieved company-level market share value(s): 12%",
            "omits retrieved funding stage value(s): Series B",
            "must state that monthly price usd is not reported",
        ):
            self.assertTrue(any(reason in gap for gap in gaps), (reason, gaps))

    def test_amount_matching_accepts_equivalent_format_without_matching_substrings(self):
        self.assertTrue(answers._pricing_value_is_present("1200", "$1,200.00 monthly", numeric=True))
        self.assertFalse(answers._pricing_value_is_present("1200", "$12,000 monthly", numeric=True))

    def test_no_entity_evidence_produces_explicit_coverage_gaps(self):
        plan = answers._market_entry_coverage_plan(self.query, [])
        gaps = answers._market_entry_coverage_gaps("No source reports were available.", plan)
        self.assertTrue(any("No market segment names" in gap for gap in gaps))
        self.assertTrue(any("No competitor names" in gap for gap in gaps))

    def test_competitor_rows_and_columns_are_read_as_comparison_fields(self):
        by_row = (
            "| Company | Funding stage | Monthly price (USD) |\n"
            "| --- | --- | --- |\n| Cedar | Series B | $1,200.00 |\n"
            "| Juniper | Not reported | Not reported |"
        )
        lines = answers._competitor_answer_lines(by_row, "Cedar")
        self.assertIn("Cedar Funding stage: Series B", lines)
        self.assertIn("Cedar Monthly price (USD): $1,200.00", lines)
        gaps = answers._market_entry_coverage_gaps(by_row, self.plan)
        self.assertFalse(any("Cedar omits" in gap or "'Cedar' omits retrieved monthly_price_usd" in gap for gap in gaps))
        by_column = "| Metric | Cedar |\n| --- | --- |\n| Series B | Yes |\n| broken |"
        self.assertIn("Cedar Cedar: Yes", answers._competitor_answer_lines(by_column, "Cedar"))

    def test_unique_ranks_require_recommendation_addressing_top_segments_tradeoff(self):
        ranked = "Retail Rank: 1\nWholesale Rank: 2\nI recommend Wholesale because of its trade-off."
        gaps = answers._market_entry_coverage_gaps(ranked, self.plan)
        self.assertTrue(any("must name the rank-1 segment" in gap for gap in gaps))
        revised = ranked + "\nI recommend Retail because its trade-off is lower growth."
        self.assertFalse(any("must name the rank-1 segment" in gap for gap in answers._market_entry_coverage_gaps(revised, self.plan)))

    def test_dimension_checklist_names_matching_sources(self):
        evidence = [RetrievedEvidence(text="The market segment is Retail.", source="Market report", metadata={})]
        checklist = answers._format_dimension_evidence_checklist(["market segment", "unknown fixture"], evidence)
        self.assertEqual(checklist.splitlines(), ["market segment: S1", "unknown fixture: no directly matching evidence item"])
