import json
from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.schema.agent_orchestration import QueryProcessingResult
from app.schema.evaluation import AnswerEvaluation
from app.schema.retrieval import GeneratedAnswer, RAGQueryResponse, RetrievedEvidence, RetrievalSummary
from app.service.query_management import repository
from app.service.query_management.errors import QueryLogPersistenceError, QuerySessionNotFoundError
from app.service.retrieval.retrieval_planner import build_retrieval_plan

ensure_history_table = repository._ensure_query_log_table


class QueryHistoryRepositoryTests(TestCase):
    def setUp(self):
        self.session_id, self.query_id = UUID(int=1), UUID(int=2)
        self.owner = {"session_id": self.session_id, "user_id": "owner"}
        self.connection = Mock()
        engine = Mock(dialect=postgresql.dialect())
        engine.begin.return_value = nullcontext(self.connection)
        engine.connect.return_value = nullcontext(self.connection)
        self.get_engine = self.enterContext(patch.object(repository, "get_document_engine", return_value=engine))
        self.enterContext(patch.object(repository, "query_table_name", "query history"))
        self.ensure = self.enterContext(patch.object(repository, "_ensure_query_log_table"))
        self.touch = self.enterContext(patch.object(repository, "touch_query_session"))
        self.begin_args = {**self.owner, "query_id": self.query_id, "query": "Market demand", "top_k": 10}

    def test_terminal_updates_are_owner_scoped_and_only_transition_started_rows(self):
        self.connection.execute.return_value.rowcount = 1
        target = {"query_id": self.query_id, **self.owner}
        repository.complete_nonretrieval_query_log(
            **target, query=" Market   DEMAND ", answer="Specify a region.", response_kind="clarification",
        )
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("retrieval_plan = NULL", str(statement))
        self.assertIn("AND status = 'started'", str(statement))
        self.assertEqual(parameters["normalized_query"], "market demand")
        self.assertEqual(parameters["response_kind"], "clarification")
        repository.fail_query_log(**target, error_stage="x" * 101)
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("status = 'failed'", str(statement))
        self.assertIn("AND session_id = :session_id", str(statement))
        self.assertIn("AND user_id = :user_id", str(statement))
        self.assertEqual(parameters["error_stage"], "x" * 100)

    def completion(self, status="ready"):
        evidence = RetrievedEvidence(text="Demand grew.", source="Report", metadata={})
        response = RAGQueryResponse(
            query_id=self.query_id, session_id=self.session_id, query="Market demand",
            answer="Demand grew." if status == "ready" else None, answer_status=status,
            evidence_status="sufficient", citations=[],
            retrieval_summary=RetrievalSummary(
                retrieval_methods=["semantic"], retrieved_evidence_count=1, cited_evidence_count=0,
            ),
            evaluation=AnswerEvaluation(relevance=0.8),
        )
        result = QueryProcessingResult(
            plan=build_retrieval_plan("Market demand", selected_methods=["semantic"]),
            evidence=[evidence], generated_answer=GeneratedAnswer(answer="Draft", evidence_sufficient=True, citations=[]),
            delegation_reason="Direct lookup", specialist_tasks=[], supervisor_selected_tools=["semantic"],
            agent_findings=[], specialist_evidence=[],
        )
        repository.complete_query_log(
            query_id=self.query_id, **self.owner, response=response, processing=result,
            answer_for_review="Draft for reviewer@example.test", human_handoff={"triggered": status == "pending_human_review"},
            conversation_context_used={"memory": "Earlier context"},
        )

    def test_completion_separates_public_history_from_reviewer_details(self):
        for status, kind in (("ready", "answer"), ("pending_human_review", "handoff"), ("clarification", "clarification")):
            with self.subTest(status=status):
                self.connection.execute.reset_mock()
                self.connection.execute.return_value.rowcount = 1
                self.completion(status)
                update, insert = self.connection.execute.call_args_list
                self.assertIn("AND status = 'started'", str(update.args[0]))
                self.assertEqual(update.args[1]["response_kind"], kind)
                self.assertEqual(update.args[1]["answer"], "Demand grew." if status == "ready" else None)
                self.assertIn("ON CONFLICT (query_id) DO UPDATE", str(insert.args[0]))
                trace = json.loads(insert.args[1]["orchestration"])
                self.assertEqual(trace["generated_answer_for_review"], "Draft for [redacted]")
                self.assertEqual(trace["answer_evaluation"]["relevance"], 0.8)
                self.assertEqual(trace["conversation_context_used"], {"memory": "Earlier context"})
                self.assertEqual(json.loads(insert.args[1]["retrieved_evidence"])[0]["text"], "Demand grew.")

    def test_execution_detail_failure_preserves_completed_answer(self):
        failure = OperationalError("INSERT", {}, RuntimeError("detail write failed"))
        for detail in (Mock(rowcount=0), failure):
            with self.subTest(detail=detail):
                self.connection.execute.reset_mock()
                self.connection.execute.side_effect = [Mock(rowcount=1), detail]
                with self.assertLogs(repository.logger, level="ERROR") as captured:
                    self.completion()
                self.assertEqual(self.connection.execute.call_count, 2)
                self.assertIn("completed answer remains persisted", captured.output[0])

    def test_completion_failure_prevents_execution_detail_write(self):
        for update in (Mock(rowcount=0), SQLAlchemyError("db unavailable")):
            with self.subTest(update=update):
                self.connection.execute.reset_mock()
                self.connection.execute.side_effect = [update]
                with self.assertRaises(QueryLogPersistenceError):
                    self.completion()
                self.connection.execute.assert_called_once()

    def test_history_initialization_migrates_before_enforcing_handoff_constraints(self):
        self.addCleanup(ensure_history_table.cache_clear)
        with (
            patch.object(repository, "_ensure_query_log_table", ensure_history_table),
            patch.object(repository, "query_execution_table_name", "query execution"),
            patch.object(repository, "initialize_query_session_storage") as sessions,
        ):
            repository.initialize_query_history_storage()
        statements = [call.args[0] for call in self.connection.exec_driver_sql.call_args_list]
        table = next(sql for sql in statements if 'CREATE TABLE IF NOT EXISTS "query execution"' in sql)
        self.assertIn('REFERENCES "query history"(query_id)', table)
        backfill = next(i for i, sql in enumerate(statements) if "SET human_handoff = orchestration" in sql)
        constrain = next(i for i, sql in enumerate(statements) if "human_handoff SET NOT NULL" in sql)
        self.assertLess(backfill, constrain)
        self.assertTrue(any("ADD COLUMN IF NOT EXISTS document_selection" in sql for sql in statements))
        sessions.assert_called_once_with()

    def test_review_save_stores_reviewer_metadata_only_for_existing_evaluations(self):
        for matched in (True, False):
            with self.subTest(matched=matched):
                self.connection.execute.return_value.rowcount = int(matched)
                self.assertEqual(repository.save_human_evaluation_review(
                    query_id=self.query_id, reviewer_id="admin", review={"relevance": 0.8},
                ), matched)
                statement, parameters = self.connection.execute.call_args.args
                self.assertIn("orchestration ? 'answer_evaluation'", str(statement))
                self.assertEqual(parameters["query_id"], self.query_id)
                saved = json.loads(parameters["human_evaluation"])
                self.assertEqual(saved["reviewer_id"], "admin")
                self.assertEqual(saved["relevance"], 0.8)
                self.assertIn("reviewed_at", saved)

    def test_calibration_samples_and_review_bundle_decode_legacy_json(self):
        mappings = self.connection.execute.return_value.mappings
        mappings.return_value = [{"automated": '{"relevance":0.5}', "human": {"relevance": 0.8}}]
        self.assertEqual(repository.list_human_evaluation_samples(), [
            {"automated": {"relevance": 0.5}, "human": {"relevance": 0.8}},
        ])
        mappings.return_value = [{"query_id": self.query_id, "query_text": "Demand"}]
        self.assertEqual(repository.list_pending_human_evaluation_reviews(limit=3, offset=2), [
            {"query_id": self.query_id, "query": "Demand"},
        ])
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("x.human_evaluation IS NULL", str(statement))
        self.assertEqual(parameters, {"limit": 3, "offset": 2})
        mappings.return_value = Mock()
        mappings.return_value.first.side_effect = [
            {"query_text": "Demand", "evaluation": '{"relevance":0.5}',
             "retrieved_evidence": '[{"text":"Report"}]', "llm_attempts": "[]"},
            None,
        ]
        result = repository.get_evaluation_review_context(self.query_id)
        self.assertEqual(result["query"], "Demand")
        self.assertEqual(result["evaluation"], {"relevance": 0.5})
        self.assertEqual(result["retrieved_evidence"], [{"text": "Report"}])
        self.assertIsNone(result["llm_provider"])
        self.assertIsNone(repository.get_evaluation_review_context(self.query_id))

    def test_review_storage_failures_use_public_repository_error(self):
        failure = SQLAlchemyError("database offline")
        self.connection.execute.side_effect = failure
        for call in (
            lambda: repository.save_human_evaluation_review(query_id=self.query_id, reviewer_id="admin", review={}),
            repository.list_human_evaluation_samples,
            lambda: repository.list_pending_human_evaluation_reviews(limit=3, offset=2),
            lambda: repository.get_evaluation_review_context(self.query_id),
            lambda: repository.fail_query_log(query_id=self.query_id, **self.owner, error_stage="retrieval"),
        ):
            with self.subTest(call=call), self.assertRaises(QueryLogPersistenceError) as raised:
                call()
            self.assertIs(raised.exception.__cause__, failure)

    def test_begin_validates_session_before_accessing_history(self):
        self.touch.side_effect = QuerySessionNotFoundError()
        with self.assertRaises(QuerySessionNotFoundError):
            repository.begin_query_log(**self.begin_args)
        self.touch.assert_called_once_with(**self.owner)
        self.get_engine.assert_not_called()
        self.connection.execute.assert_not_called()

    def test_begin_binds_session_and_document_selection(self):
        self.connection.execute.return_value.rowcount = 1
        repository.begin_query_log(**self.begin_args, document_ids=["doc-1"], document_selection={"mode": "selected"})
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn('INSERT INTO "query history"', str(statement))
        self.assertIn("'started'", str(statement))
        self.assertEqual(parameters["query_text"], self.begin_args["query"])
        self.assertEqual(parameters["session_id"], self.session_id)
        self.assertEqual(json.loads(parameters["document_ids"]), ["doc-1"])
        self.assertEqual(json.loads(parameters["document_selection"]), {"mode": "selected"})
        self.assertEqual(json.loads(parameters["llm_attempts"]), [])

    def test_begin_requires_exactly_one_inserted_row(self):
        for count in (0, 2):
            with self.subTest(count=count), self.assertRaises(QueryLogPersistenceError):
                self.connection.execute.return_value.rowcount = count
                repository.begin_query_log(**self.begin_args)

    def test_query_history_list_and_detail_parse_legacy_json_and_keep_scope(self):
        row = {
            "query_text": "Market demand", "document_ids": '["doc-1"]', "sources": None,
            "llm_attempts": '[{"prompt":"answer","provider":"azure","model":"m1","requested_model":"m1","status":"succeeded"}]',
        }
        rows = self.connection.execute.return_value.mappings
        rows.return_value = [row]
        result, = repository.list_query_logs(**self.owner, limit=9, offset=2)
        statement, parameters = self.connection.execute.call_args.args
        self.assertIn("user_id = :user_id AND session_id = :session_id", str(statement))
        self.assertEqual(parameters, {**self.owner, "limit": 9, "offset": 2})
        self.assertEqual(result["query"], "Market demand")
        self.assertEqual(result["document_ids"], ["doc-1"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["response_kind"], "answer")
        self.assertEqual((result["llm_provider"], result["llm_model"]), ("azure", "m1"))
        rows.return_value = Mock()
        rows.return_value.first.side_effect = [row, None]
        self.assertEqual(repository.get_query_log(query_id=self.query_id, **self.owner), result)
        self.assertIsNone(repository.get_query_log(query_id=self.query_id, user_id="owner"))
        statement, parameters = self.connection.execute.call_args.args
        self.assertNotIn("session_id = :session_id", str(statement))
        self.assertEqual(parameters, {"query_id": self.query_id, "user_id": "owner"})

    def test_storage_errors_preserve_original_cause(self):
        failure = SQLAlchemyError("storage unavailable")
        self.connection.execute.side_effect = failure
        for operation in (
            lambda: repository.begin_query_log(**self.begin_args),
            lambda: repository.list_query_logs(**self.owner, limit=1, offset=0),
            lambda: repository.get_query_log(query_id=self.query_id, **self.owner),
        ):
            with self.assertRaises(QueryLogPersistenceError) as raised:
                operation()
            self.assertIs(raised.exception.__cause__, failure)

    def test_strict_json_normalizes_nonfinite_values_and_redacts_private_fields(self):
        encoded = repository._json_dumps({
            1: (float("inf"), float("nan"), "a\x00b"),
            "password": "private", "reference": self.query_id,
        })
        self.assertEqual(json.loads(encoded), {
            "1": [None, None, "a\ufffdb"], "password": "[redacted]", "reference": str(self.query_id),
        })

    def test_evidence_serialization_merges_provenance_by_stable_identity(self):
        evidence = RetrievedEvidence(
            text="Demand rose.", source="Market report",
            metadata={"evidence_id": "EV-shared", "user_id": "owner", "_internal": True},
            retrieval_methods=["semantic"], source_references=["Market report"],
        )
        specialist = {
            "text": "Demand rose.", "source": "Market report",
            "metadata": {"evidence_id": "EV-shared", "user_id": "owner"},
            "retrieval_methods": ["bm25"], "source_references": ["Page 2"],
            "retrieved_by": ["market_trends"],
        }
        merged, = repository._serialize_retrieved_evidence([evidence], [specialist])
        self.assertEqual(merged["evidence_id"], "R1")
        self.assertEqual(merged["stable_evidence_id"], "EV-shared")
        self.assertEqual(merged["retrieval_phases"], ["phase1", "specialist"])
        self.assertEqual(merged["retrieved_by"], ["phase1_rag", "market_trends"])
        self.assertEqual(merged["retrieval_methods"], ["semantic", "bm25"])
        self.assertEqual(merged["source_references"], ["Market report", "Page 2"])
        self.assertEqual(merged["metadata"]["evidence_id"], "EV-shared")
        self.assertEqual(merged["metadata"]["evidence_origin"], "indexed_document")
        self.assertNotIn("user_id", merged["metadata"])
        self.assertNotIn("_internal", merged["metadata"])
