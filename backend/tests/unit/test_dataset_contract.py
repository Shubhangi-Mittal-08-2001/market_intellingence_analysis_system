from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from app.dataset_evaluation import dataset, dataset_evaluation as runner


def fixture_item(case):
    return SimpleNamespace(
        input={"question": case["input"]}, expected_output="Fixture answer",
        metadata={"case_id": case["case_id"], "request": case["request"], "checks": case["checks"]},
    )


class DatasetContractTests(TestCase):
    def test_ready_result_reports_each_distinct_contract_violation(self):
        result = {
            "http_status": 500,
            "body": {
                "answer_status": "ready", "answer": "Demand increased",
                "citations": [{"evidence_origin": "indexed_document", "source_name": "Outside selected reports"}],
                "retrieval_summary": {"retrieval_methods": ["semantic"], "cited_evidence_count": 2},
            },
        }
        expected = {
            "http_codes": [200], "statuses": ["ready"], "escalation": False,
            "routes": [["sql"]], "citation_origins": ["MCP"], "facts": ["June", "DEMAND"],
        }
        self.assertEqual(runner.check_output(result, expected), [
            "Unexpected HTTP status 500", "Missing retrieval route from ['sql']", "Missing MCP citation",
            "Citation count disagrees with retrieval summary", "Missing expected answer anchor June",
        ])
        score = runner.contract_score(output=result, metadata={"checks": expected, "request": {"documents": [0]}})
        self.assertEqual(score.value, 0)
        self.assertIn("Citation came from outside the selected reports", score.comment)

    def test_handoff_contract_detects_exposed_draft_and_missing_notification(self):
        result = {
            "http_status": 202, "fixture": "low_confidence", "notification_attempts": 0,
            "body": {"answer_status": "pending_human_review", "answer": "Withheld draft", "handoff_reason": "wrong"},
        }
        issues = runner.check_output(result, {"http_codes": [202], "statuses": ["pending_human_review"], "escalation": True})
        self.assertEqual(issues, [
            "Rejected or withheld responses must not expose an answer or citations",
            "Unexpected number of handoff notification attempts", "Unexpected handoff reason",
            "Handoff status and notification status disagree",
        ])

    def test_scoped_recall_sql_order_and_risk_are_independent(self):
        case = runner.CASES[19]
        response = {
            "http_status": 200,
            "elapsed_seconds": 2.1,
            "body": {
                "answer_status": "ready",
                "answer": "QuantVision (2017), NovaInsights (2019), MetricPro (2018), InsightAI (2021)",
                "citations": [{"evidence_origin": "SQL", "excerpt": "No matching records"}],
                "retrieval_summary": {"retrieval_methods": ["sql"], "cited_evidence_count": 1},
            },
        }
        issues = runner.check_output(response, case["checks"])
        self.assertTrue(any("out-of-order" in issue for issue in issues))
        self.assertTrue(any("Missing SQL evidence" in issue for issue in issues))
        observations = {score.name: score.value for score in runner.slo_scores(output=response, metadata=case)}
        self.assertEqual(observations["sql_ground_truth_proxy"], 0)
        self.assertEqual(observations["routing_accuracy"], 1)
        self.assertEqual(observations["latency_within_2s"], 0)

    def test_critical_risk_requires_explicit_prediction(self):
        case = runner.CASES[41]
        response = {"http_status": 200, "body": {"answer_status": "ready", "answer": "Consider critical exposure."}}
        scores = {score.name: score.value for score in runner.slo_scores(output=response, metadata=case)}
        self.assertEqual(scores["critical_misclassification_rate"], 1)
        self.assertEqual(scores["risk_prediction_present"], 0)
        response["body"]["answer"] = "Risk level: Critical\nMandatory approval is absent."
        scores = {score.name: score.value for score in runner.slo_scores(output=response, metadata=case)}
        self.assertEqual(scores["critical_misclassification_rate"], 0)
        self.assertEqual(scores["risk_classification_accuracy"], 1)

    def test_plain_text_preserves_filename_and_removes_emphasis(self):
        from app.service.plain_text import to_plain_text

        self.assertEqual(to_plain_text("_Selected_ `02_Competitor_Product_Strategy_Overview.pdf`"),
                         "Selected 02_Competitor_Product_Strategy_Overview.pdf")

    def test_live_scores_include_zero_and_exclude_unavailable_values(self):
        scores = runner.app_scores(output={"body": {"evaluation": {
            "faithfulness": 0, "faithfulness_rationale": "No support", "relevance": None,
            "confidence": 0.5, "context_precision": 1,
        }}})
        self.assertEqual({score.name: score.value for score in scores}, {
            "faithfulness": 0, "confidence": 0.5, "context_precision": 1,
        })
        self.assertEqual(scores[0].comment, "No support")
        self.assertEqual(runner.app_scores(output={"fixture": "controlled"}), [])

    def test_experiment_summary_counts_failed_and_missing_results(self):
        controlled = SimpleNamespace(
            item=SimpleNamespace(metadata={"request": {"fixture": "fixture"}, "case_id": "controlled"}),
            evaluations=[runner.Evaluation(name="golden_contract", value=1)],
        )
        live = SimpleNamespace(
            item=SimpleNamespace(metadata={"request": {}, "case_id": "live"}),
            evaluations=[runner.Evaluation(name="faithfulness", value=0.5)],
        )
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(runner.summarize(SimpleNamespace(item_results=[controlled, live]), 3), 1)
        for line in (
            "Controlled contracts passed: 1/1", "Live contracts passed: 0/1",
            "faithfulness: mean 0.500", "relevance: no delivered live scores", "received 2",
        ):
            self.assertIn(line, output.getvalue())


class DatasetCommandTests(TestCase):
    def setUp(self):
        self.dataset = Mock(items=[fixture_item(case) for case in reversed(runner.CASES)])
        self.langfuse = Mock()
        self.langfuse.get_dataset.return_value = self.dataset
        self.enterContext(patch.object(runner, "get_langfuse_client", return_value=self.langfuse))
        self.session = MagicMock()
        self.session.__enter__.return_value = self.session
        self.session.headers = {}
        self.session.request.return_value = Mock()
        self.enterContext(patch.object(runner.requests, "Session", return_value=self.session))

    def test_follow_up_selection_includes_seed_and_passes_http_configuration(self):
        follow_up = next(case for case in runner.CASES if case["request"].get("turn") == 2)
        seed = next(case for case in runner.CASES if
                    case["request"].get("turn") == 1
                    and case["request"]["conversation"] == follow_up["request"]["conversation"])
        case_ids = sorted([seed["case_id"], follow_up["case_id"]])
        experiment = self.dataset.run_experiment.return_value
        experiment.item_results = [
            SimpleNamespace(item=fixture_item(case), evaluations=[runner.Evaluation(name="golden_contract", value=1)])
            for case in (seed, follow_up)
        ]
        with (
            patch("sys.argv", ["dataset_evaluation", "--case", follow_up["case_id"]]),
            patch.dict("os.environ", {
                "MARKETLENS_EVAL_URL": "http://evaluation.example.test/",
                "MARKETLENS_EVAL_TIMEOUT": "21",
                "MARKETLENS_EVAL_TOKEN": "fixture-token",
            }),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(runner.main(), 0)
        self.assertEqual([item.metadata["case_id"] for item in self.dataset.items], case_ids)
        self.assertIn("Running cases " + ", ".join(case_ids), output.getvalue())
        self.session.request.assert_called_once_with("GET", "http://evaluation.example.test/health", timeout=21.0)
        self.assertEqual(self.session.headers["Authorization"], "Bearer fixture-token")
        self.assertEqual(self.dataset.run_experiment.call_args.kwargs["evaluators"], [runner.contract_score, runner.app_scores, runner.slo_scores])
        self.langfuse.flush.assert_called_once_with()


    def test_invalid_dataset_stops_before_live_requests_and_flushes(self):
        self.dataset.items.pop()
        with patch("sys.argv", ["dataset_evaluation"]), self.assertRaisesRegex(RuntimeError, "Unexpected dataset"):
            runner.main()
        self.session.request.assert_not_called()
        self.dataset.run_experiment.assert_not_called()
        self.langfuse.flush.assert_called_once_with()


class DatasetPublishingTests(TestCase):
    def test_publish_preserves_golden_contract_and_uses_stable_ids(self):
        client = Mock()
        with (
            patch("sys.argv", ["dataset"]),
            patch.object(dataset, "get_langfuse_client", return_value=client),
            redirect_stdout(StringIO()),
        ):
            dataset.main()
            first_ids = [call.kwargs["id"] for call in client.create_dataset_item.call_args_list]
            self.assertEqual(len(set(first_ids)), 50)
            for case, call in zip(dataset.CASES, client.create_dataset_item.call_args_list, strict=True):
                self.assertEqual(call.kwargs["input"], {"question": case["input"]})
                self.assertEqual(call.kwargs["expected_output"], case["expected"])
                self.assertEqual(call.kwargs["metadata"]["checks"], case["checks"])
            client.reset_mock()
            dataset.main()
            self.assertEqual([call.kwargs["id"] for call in client.create_dataset_item.call_args_list], first_ids)
        client.flush.assert_called_once_with()

    def test_check_validates_without_publishing_and_rejects_bad_distribution(self):
        with (
            patch("sys.argv", ["dataset", "--check"]),
            patch.object(dataset, "get_langfuse_client") as get_client,
            redirect_stdout(StringIO()),
        ):
            dataset.main()
            with patch.object(dataset, "CASES", dataset.CASES[:-1]):
                with self.assertRaisesRegex(RuntimeError, "Invalid golden dataset distribution"):
                    dataset.main()
        get_client.assert_not_called()

    def test_client_requires_both_credentials_and_prefers_explicit_base_url(self):
        with (
            patch.object(dataset, "load_dotenv"),
            patch.object(dataset, "Langfuse") as factory,
            patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": "public-fixture"}, clear=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "LANGFUSE_SECRET_KEY"):
                dataset.get_langfuse_client()
            factory.assert_not_called()
            with patch.dict("os.environ", {
                "LANGFUSE_SECRET_KEY": "secret-fixture", "LANGFUSE_HOST": "https://legacy.example.test",
                "LANGFUSE_BASE_URL": "https://preferred.example.test",
            }):
                self.assertIs(dataset.get_langfuse_client(), factory.return_value)
        factory.assert_called_once_with(
            public_key="public-fixture", secret_key="secret-fixture", base_url="https://preferred.example.test",
        )

