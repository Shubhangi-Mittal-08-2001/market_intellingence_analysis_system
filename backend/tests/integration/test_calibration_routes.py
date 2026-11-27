from unittest import TestCase
from unittest.mock import patch
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import calibration
from app.schema.evaluation import ANSWER_EVALUATOR_VERSION
from app.security.security import get_authenticated_user
from app.service.query_management.errors import QueryLogPersistenceError


class CalibrationRoutesTests(TestCase):
    def setUp(self):
        self.query_id = UUID(int=1)
        self.identity = {"role": "admin", "user_id": "reviewer"}
        app = FastAPI()
        app.include_router(calibration.router)
        app.dependency_overrides[get_authenticated_user] = lambda: self.identity
        self.client = self.enterContext(TestClient(app))
        self.review_path = f"/queries/{self.query_id}/evaluation-review"
        self.label = {"relevance": 0.8, "evaluator_correct": True}
        self.get_review = self.enterContext(patch.object(calibration, "get_evaluation_review_context"))
        self.save = self.enterContext(patch.object(calibration, "save_human_evaluation_review"))
        self.samples = self.enterContext(patch.object(calibration, "list_human_evaluation_samples"))
        self.pending = self.enterContext(patch.object(calibration, "list_pending_human_evaluation_reviews"))

    def requests(self):
        return [
            (self.client.get, self.review_path, {}, self.get_review),
            (self.client.post, self.review_path, {"json": self.label}, self.save),
            (self.client.get, "/evaluation/calibration", {}, self.samples),
            (self.client.get, "/evaluation/pending-reviews", {}, self.pending),
        ]

    def test_every_review_endpoint_rejects_non_admin_before_storage(self):
        self.identity["role"] = "user"
        for call, path, options, storage in self.requests():
            with self.subTest(method=call.__name__, path=path):
                self.assertEqual(call(path, **options).status_code, 403)
                storage.assert_not_called()

    def test_read_and_save_review_use_query_id_and_authenticated_reviewer(self):
        citation = {"citation_id": "S1", "source_name": "Market report", "page_number": 2}
        self.get_review.return_value = {
            "query_id": self.query_id, "query": "Market demand", "generated_answer": "Demand grew.",
            "retrieved_evidence": [{"text": "Market report"}], "evaluation": {"relevance": 0.6, "confidence_rationale": "Limited evidence."},
            "citations": [citation],
        }
        self.save.return_value = True
        context = self.client.get(self.review_path)
        self.assertEqual(context.status_code, 200)
        self.assertEqual(context.json()["retrieved_evidence"], [{"text": "Market report"}])
        self.assertEqual(context.json()["evaluation"]["relevance"], 0.6)
        self.assertEqual(context.json()["evaluation"]["confidence_rationale"], "Limited evidence.")
        self.assertEqual(context.json()["citations"], [citation])
        saved = self.client.post(self.review_path, json={**self.label, "faithfulness": None})
        self.assertEqual(saved.status_code, 200)
        self.assertTrue(saved.json()["saved"])
        self.get_review.assert_called_once_with(query_id=self.query_id)
        self.save.assert_called_once_with(query_id=self.query_id, reviewer_id="reviewer", review=self.label)

    def test_absent_review_and_invalid_labels_are_distinguished(self):
        self.get_review.return_value = None
        self.save.return_value = False
        self.assertEqual(self.client.get(self.review_path).status_code, 404)
        self.assertEqual(self.client.post(self.review_path, json=self.label).status_code, 404)
        self.save.reset_mock()
        self.assertEqual(self.client.post(self.review_path, json={**self.label, "relevance": 1.1}).status_code, 422)
        self.save.assert_not_called()

    def test_report_computes_calibration_from_persisted_labels(self):
        self.samples.return_value = [{
            "automated": {"evaluator_version": ANSWER_EVALUATOR_VERSION, "relevance": 0.5, "confidence": 0.8},
            "human": self.label,
        }]
        response = self.client.get("/evaluation/calibration")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["reviewed_query_count"], 1)
        self.assertAlmostEqual(result["relevance"]["mean_absolute_error"], 0.3)
        self.assertAlmostEqual(result["confidence_brier_score"], 0.04)

    def test_pending_review_filters_and_serializes_rows(self):
        self.pending.return_value = [{
            "query_id": self.query_id, "session_id": UUID(int=2), "user_id": "owner",
            "query": "Market demand", "created_at": "2025-01-02T00:00:00Z",
            "notification_status": "failed",
        }]
        path = "/evaluation/pending-reviews"
        self.assertEqual(self.client.get(path, params={"limit": 101}).status_code, 422)
        self.pending.assert_not_called()
        result = self.client.get(path, params={"limit": 3, "offset": 2})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()[0]["notification_status"], "failed")
        self.pending.assert_called_once_with(limit=3, offset=2)

    def test_persistence_failure_returns_public_error_on_each_route(self):
        for call, path, options, storage in self.requests():
            with self.subTest(method=call.__name__, path=path):
                failure = QueryLogPersistenceError("private database diagnostic")
                storage.side_effect = failure
                response = call(path, **options)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json(), {"detail": failure.public_message})
