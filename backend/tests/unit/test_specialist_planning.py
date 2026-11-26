import json
from unittest import TestCase

from pydantic import ValidationError

from app.service.agents.specialist_workflow import _parse_specialist_plan


class SpecialistPlanningTests(TestCase):
    def test_valid_plan_passes_without_repair(self):
        plan, repairs = _parse_specialist_plan(json.dumps({
            "context_sufficient": False,
            "missing_evidence": ["Current pricing"],
            "retrieval_methods": ["sql"],
            "external_search_needed": False,
            "external_search_query": None,
        }))
        self.assertEqual(plan.retrieval_methods, ["sql"])
        self.assertEqual(plan.missing_evidence, ["Current pricing"])
        self.assertFalse(plan.external_search_needed)
        self.assertEqual(repairs, [])

    def test_planner_repairs_duplicate_methods_and_external_search_aliases(self):
        plan, repairs = _parse_specialist_plan(json.dumps({
            "context_sufficient": "yes",
            "missing_evidence": "Current pricing",
            "retrieval_methods": [" SQL ", "sql", "web_search", "unrecognized"],
            "external_search_query": "Retail pricing",
        }))
        self.assertEqual(plan.retrieval_methods, ["sql"])
        self.assertEqual(plan.missing_evidence, ["Current pricing"])
        self.assertTrue(plan.external_search_needed)
        self.assertEqual(plan.external_search_query, "Retail pricing")
        self.assertFalse(plan.context_sufficient)
        self.assertTrue(any("unrecognized" in repair for repair in repairs))

    def test_malformed_payloads_remain_validation_errors(self):
        for raw in ("not JSON", "[]", "null"):
            with self.subTest(raw=raw), self.assertRaises(ValidationError):
                _parse_specialist_plan(raw)
