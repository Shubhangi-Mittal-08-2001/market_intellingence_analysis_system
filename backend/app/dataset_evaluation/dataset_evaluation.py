"""Run MarketLens golden cases as a Langfuse dataset experiment.

From backend, run:
    python -m app.dataset_evaluation.dataset_evaluation
    python -m app.dataset_evaluation.dataset_evaluation --case ML-01 ML-16 ML-50
    python -m app.dataset_evaluation.dataset_evaluation --check

The three-case example covers document retrieval, SQL lookup, and controlled
handoff when the review notification fails.

For a live run, first upload the dataset with the dataset module. Start the API
with python -m uvicorn main:app, install the four starter SQL tables with their
sample rows, and upload all seven starter PDFs as the evaluation user. Set
MARKETLENS_EVAL_TOKEN for an Auth0-protected API and MARKETLENS_EVAL_URL if the
API is not on http://127.0.0.1:8000. Configure an isolated evaluation deployment
and direct its review emails to a test mailbox. Live queries create history
and could trigger review notifications on regressions.

Controlled cases exercise the actual query route and handoff policy with
synthetic boundary inputs and a stubbed email sender. The --check command runs
those cases and request-envelope checks locally without Langfuse or a live API.
Read the expected reference in Langfuse for qualitative review of each answer.
Review the application's query.processing trace for specialist dispatch,
refinement, and delegation details, which the query API does not expose.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import os
import re
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from langfuse import Evaluation
import requests

from app.dataset_evaluation.dataset import (
    CASES, DATASET_NAME, HANDOFF_STATUSES, STARTER_REPORTS, get_langfuse_client,
)

FIXTURE_REASONS = {
    "low_faithfulness": "faithfulness below threshold",
    "low_relevance": "answer relevance below threshold",
    "low_confidence": "LLM judge confidence below threshold",
    "evaluation_unavailable": "faithfulness evaluation unavailable",
    "notification_failure": "faithfulness below threshold",
    "no_context": "retrieval returned no context",
}


def query_router_app():
    from fastapi import FastAPI

    from app.routes.query import get_authenticated_query_user, router

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_authenticated_query_user] = lambda: {"user_id": "marketlens-eval"}
    return app


def controlled_query(question, fixture):
    """Inject boundary conditions while leaving real policy and serialization active."""
    from fastapi.testclient import TestClient

    from app.schema.evaluation import AnswerEvaluation
    from app.schema.retrieval import GeneratedAnswer, RetrievedEvidence
    from app.service.retrieval import query_service
    from app.service.retrieval.conversation_memory import QueryScopeDecision

    scores = dict.fromkeys(("faithfulness", "relevance", "confidence"), 1.0)
    statuses = {f"{metric}_status": "scored" for metric in scores}
    if fixture in {"low_faithfulness", "low_relevance", "low_confidence"}:
        scores[fixture.removeprefix("low_")] = 0.0
    if fixture == "notification_failure":
        scores["faithfulness"] = 0.0
    if fixture == "evaluation_unavailable":
        scores["faithfulness"] = None
        statuses["faithfulness_status"] = "unavailable"
    evaluation = AnswerEvaluation(
        **scores, **statuses,
        context_precision={"low_context_precision": 0.0, "missing_precision": None}.get(fixture, 1.0),
        context_precision_status="unavailable" if fixture == "missing_precision" else "scored",
    )
    answer = "QuantEdge offers predictive forecasting."
    evidence = [] if fixture == "no_context" else [
        RetrievedEvidence(text=answer, source="Synthetic test report", metadata={})
    ]
    processing = SimpleNamespace(
        plan=SimpleNamespace(normalized_query=question, query_type="semantic", retrieval_methods=["semantic"]),
        evidence=evidence,
        generated_answer=GeneratedAnswer(
            answer=answer, evidence_sufficient=bool(evidence), citations=["S1"] if evidence else [],
        ),
        supervisor_selected_tools=[],
        delegation_reason=None,
        specialist_tasks=[],
        agent_findings=[],
        specialist_evidence=[],
    )
    disposition = "unavailable" if fixture == "scope_unavailable" else "in_scope"
    with ExitStack() as stack:
        stack.enter_context(patch.object(
            query_service, "classify_query_scope", return_value=QueryScopeDecision(disposition=disposition)
        ))
        for name in ("begin_query_log", "complete_query_log", "complete_nonretrieval_query_log"):
            stack.enter_context(patch.object(query_service, name))
        stack.enter_context(patch.object(query_service, "get_session_summary", return_value=""))
        stack.enter_context(patch.object(query_service, "process_in_scope_query", return_value=processing))
        stack.enter_context(patch.object(query_service, "evaluate_final_answer", return_value=evaluation))
        notify = stack.enter_context(patch.object(
            query_service, "send_handoff_email", return_value=fixture != "notification_failure"
        ))
        stack.enter_context(patch("app.routes.query.store_completed_turn_summary"))
        client = stack.enter_context(TestClient(query_router_app(), raise_server_exceptions=False))
        response = client.post("/query", json={"query": question, "session_id": str(uuid4())})
    return output(response, fixture=fixture, notification_attempts=notify.call_count)


def output(response, **details):
    try:
        body = response.json()
    except ValueError:
        body = {}
    return {"http_status": response.status_code, "body": body if isinstance(body, dict) else {}, **details}


class LiveQueries:
    """Send isolated API queries and reuse a session only for the memory pair."""

    def __init__(self, client):
        self.client = client
        self.sessions = {}
        self.turns = {}

    def report_id(self, index):
        filename = STARTER_REPORTS[index]
        response = self.client.get("/documents", params={"status": "processed", "filename": filename})
        response.raise_for_status()
        for document in response.json():
            if document["filename"] == filename:
                return document["document_id"]
        raise RuntimeError(f"Missing processed evaluation fixture: {filename}")

    def __call__(self, *, item, **kwargs):
        data = {**item.metadata["request"], "query": item.input["question"]}
        if fixture := data.get("fixture"):
            return controlled_query(data["query"], fixture)
        conversation = data.get("conversation")
        try:
            if data.get("turn") == 2 and self.turns.get(conversation) != 1:
                return {"error": "The conversation seed did not return a ready answer."}
            session_id = self.sessions.get(conversation)
            if data.get("session_scope") == "unknown":
                session_id = str(uuid4())
            elif session_id is None:
                session = self.client.post("/sessions")
                session.raise_for_status()
                session_id = session.json()["session_id"]
                if conversation:
                    self.sessions[conversation] = session_id
            payload = {"query": data["query"], "session_id": session_id, "top_k": data.get("top_k", 5)}
            documents = [self.report_id(index) for index in data.get("documents", [])]
            if data.get("document_scope") == "unknown":
                documents = [str(uuid4())]
            if data.get("document_scope") == "duplicate":
                document_id = self.report_id(0)
                documents = [document_id, document_id]
            if documents:
                payload["document_ids"] = documents
            result = output(self.client.post("/query", json=payload))
            if conversation and result["body"].get("answer_status") == "ready":
                self.turns[conversation] = data["turn"]
            return result
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else None
            return {"error": f"{type(exc).__name__} (HTTP {status})"}
        except (KeyError, RuntimeError, ValueError) as exc:
            message = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            return {"error": message}


def check_output(result, expected):
    """Check the response contract, evidence routes, citation origins and factual anchors."""
    if not result or "error" in result:
        return [result.get("error", "No result") if result else "No result"]
    body = result["body"]
    status = body.get("answer_status")
    citations = body.get("citations") or []
    summary = body.get("retrieval_summary") or {}
    routes = set(summary.get("retrieval_methods", []))
    origins = {citation.get("evidence_origin") for citation in citations}
    answer = body.get("answer") or ""
    issues = []
    if result["http_status"] not in expected["http_codes"]:
        issues.append(f"Unexpected HTTP status {result['http_status']}")
    if expected["statuses"] and status not in expected["statuses"]:
        issues.append(f"Unexpected answer status {status}")
    if (status in HANDOFF_STATUSES) != expected["escalation"]:
        issues.append("Unexpected escalation decision")
    if expected["escalation"] or not expected["statuses"]:
        if answer or citations:
            issues.append("Rejected or withheld responses must not expose an answer or citations")
    if status in {"ready", "clarification", "out_of_scope", "no_evidence"} and not answer.strip():
        issues.append("Expected a user-facing answer")
    if status in {"clarification", "out_of_scope", "no_evidence"} and citations:
        issues.append("Unexpected citations on a non-answer response")
    if status in {"ready", "no_evidence"}:
        for options in expected["routes"]:
            if not set(options) & routes:
                issues.append(f"Missing retrieval route from {options}")
    if status == "ready":
        for origin in expected["citation_origins"]:
            if origin not in origins:
                issues.append(f"Missing {origin} citation")
        if len(citations) != summary.get("cited_evidence_count"):
            issues.append("Citation count disagrees with retrieval summary")
        for pattern in expected["facts"]:
            if not re.search(pattern, answer, re.IGNORECASE):
                issues.append(f"Missing expected answer anchor {pattern}")
    if fixture := result.get("fixture"):
        if result["notification_attempts"] != int(expected["escalation"]):
            issues.append("Unexpected number of handoff notification attempts")
        if expected["escalation"] and body.get("handoff_reason") != FIXTURE_REASONS[fixture]:
            issues.append("Unexpected handoff reason")
        if status in HANDOFF_STATUSES:
            notification = "sent" if status == "pending_human_review" else "failed"
            if body.get("handoff_notification_status") != notification:
                issues.append("Handoff status and notification status disagree")
        if fixture == "low_context_precision" and (body.get("evaluation") or {}).get("context_precision") != 0:
            issues.append("Context precision should still be recorded")
    return issues


def contract_score(*, output, metadata, **kwargs):
    issues = check_output(output, metadata["checks"])
    documents = metadata["request"].get("documents")
    if output and documents:
        selected = {STARTER_REPORTS[index] for index in documents}
        for citation in output.get("body", {}).get("citations", []):
            if citation.get("evidence_origin") == "indexed_document" and citation["source_name"] not in selected:
                issues.append("Citation came from outside the selected reports")
    return Evaluation(name="golden_contract", value=int(not issues), comment="; ".join(issues) or "Passed")


def app_scores(*, output, **kwargs):
    """Reuse MarketLens's existing judge and keep context precision observational."""
    if not output or output.get("fixture"):
        return []
    evaluation = (output.get("body") or {}).get("evaluation") or {}
    return [
        Evaluation(name=metric, value=evaluation[metric], comment=evaluation.get(f"{metric}_rationale"))
        for metric in ("faithfulness", "relevance", "confidence", "context_precision")
        if evaluation.get(metric) is not None
    ]


def local_check():
    from fastapi.testclient import TestClient

    cases = [item for item in CASES if "fixture" in item["request"]]
    cases.append({
        "input": "Assess QuantEdge's launch risk.",
        "request": {"fixture": "no_context"},
        "case_id": "no_context_handoff",
        "checks": {"http_codes": [202], "statuses": ["pending_human_review"], "escalation": True},
    })
    cases.append({
        "input": "Assess QuantEdge's launch risk.",
        "request": {"fixture": "missing_precision"},
        "case_id": "unavailable_precision_is_telemetry",
        "checks": {
            "http_codes": [200], "statuses": ["ready"], "escalation": False,
            "routes": [], "citation_origins": [], "facts": [],
        },
    })
    failures = []
    for item in cases:
        result = controlled_query(item["input"], item["request"]["fixture"])
        failures.extend(f"{item['case_id']}: {issue}" for issue in check_output(result, item["checks"]))
    payload = {"query": "Summarize analytics market growth.", "session_id": str(uuid4()), "top_k": 5}
    envelope_cases = [
        {"query": ""}, {"query": "!!!"}, {"query": "a" * 4001}, {"top_k": 0}, {"top_k": 21},
        {"session_id": "invalid"}, {"session_id": None}, {"unexpected": True},
        {"document_ids": ["invalid"]}, {"document_ids": [str(uuid4())] * 2},
        {"document_ids": [str(uuid4()) for _ in range(101)]},
    ]
    with TestClient(query_router_app()) as client:
        for index, changes in enumerate(envelope_cases, 1):
            response = client.post("/query", json={**payload, **changes})
            if response.status_code != 422:
                failures.append(f"Envelope {index}: expected HTTP 422, received {response.status_code}")
    if failures:
        print("\n".join(failures))
        return 1
    print(f"Passed {len(cases)} controlled and {len(envelope_cases)} request-envelope checks.")
    return 0


def summarize(result, expected_count):
    """Report measured coverage separately from missing scores and fixture results."""
    metrics = defaultdict(list)
    passed = defaultdict(list)
    for item_result in result.item_results:
        item = item_result.item
        mode = "controlled" if item.metadata["request"].get("fixture") else "live"
        scores = {score.name: score.value for score in item_result.evaluations}
        passed[mode].append(scores.get("golden_contract") == 1)
        if not passed[mode][-1]:
            contract = next((score for score in item_result.evaluations if score.name == "golden_contract"), None)
            print(f"{item.metadata['case_id']}: {contract.comment if contract else 'Experiment task did not return a score'}")
        for metric in ("faithfulness", "relevance", "confidence", "context_precision"):
            if metric in scores:
                metrics[metric].append(scores[metric])
    for mode, outcomes in passed.items():
        print(f"{mode.capitalize()} contracts passed: {sum(outcomes)}/{len(outcomes)}")
    from app.config.settings import confidence_threshold, faithfulness_threshold, relevance_threshold

    thresholds = {"faithfulness": faithfulness_threshold, "relevance": relevance_threshold, "confidence": confidence_threshold}
    for metric in (*thresholds, "context_precision"):
        scores = metrics[metric]
        if not scores:
            print(f"{metric}: no delivered live scores")
            continue
        print(f"{metric}: mean {mean(scores):.3f} across {len(scores)} delivered live scores")
        if metric in thresholds:
            threshold = thresholds[metric]
            print(f"  At or above {threshold:.2f}: {sum(score >= threshold for score in scores)}/{len(scores)}")
    if len(result.item_results) != expected_count:
        print(f"Expected {expected_count} experiment results, received {len(result.item_results)}")
        return 1
    return int(not all(all(outcomes) for outcomes in passed.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Run deterministic local checks.")
    mode.add_argument(
        "--case", nargs="+", choices=[item["case_id"] for item in CASES],
        help="Run only these case IDs. A follow-up also runs its conversation seed.",
    )
    args = parser.parse_args()
    if args.check:
        with patch.dict(os.environ, {"LANGFUSE_ENABLED": "false"}):
            return local_check()
    langfuse = get_langfuse_client()
    try:
        dataset = langfuse.get_dataset(DATASET_NAME)
        expected_ids = [item["case_id"] for item in CASES]
        actual_ids = sorted((item.metadata or {}).get("case_id", "") for item in dataset.items)
        if actual_ids != expected_ids or any(
            not isinstance(item.input, dict)
            or not isinstance(item.input.get("question"), str)
            or not isinstance(item.expected_output, str)
            or not {"request", "checks"} <= item.metadata.keys()
            for item in dataset.items
        ):
            raise RuntimeError("Unexpected dataset items. Run the dataset module first.")
        dataset.items.sort(key=lambda item: item.metadata["case_id"])
        if args.case:
            selected = set(args.case)
            follow_ups = {
                item["request"]["conversation"] for item in CASES
                if item["case_id"] in selected and item["request"].get("turn") == 2
            }
            selected.update(
                item["case_id"] for item in CASES
                if item["request"].get("turn") == 1 and item["request"].get("conversation") in follow_ups
            )
            dataset.items = [item for item in dataset.items if item.metadata["case_id"] in selected]
            print("Running cases " + ", ".join(item.metadata["case_id"] for item in dataset.items))
        expected_count = len(dataset.items)
        timeout = float(os.getenv("MARKETLENS_EVAL_TIMEOUT", "330"))
        with requests.Session() as session:
            base_url = os.getenv("MARKETLENS_EVAL_URL", "http://127.0.0.1:8000").rstrip("/")
            token = os.getenv("MARKETLENS_EVAL_TOKEN")
            if token:
                session.headers["Authorization"] = f"Bearer {token}"

            def request(method, path, **kwargs):
                return session.request(method, f"{base_url}{path}", timeout=timeout, **kwargs)

            client = SimpleNamespace(
                get=lambda path, **kwargs: request("GET", path, **kwargs),
                post=lambda path, **kwargs: request("POST", path, **kwargs),
            )
            client.get("/health").raise_for_status()
            result = dataset.run_experiment(
                name="MarketLens golden evaluation",
                task=LiveQueries(client),
                evaluators=[contract_score, app_scores],
                max_concurrency=1,
            )
        print(result.format())
        return summarize(result, expected_count)
    finally:
        langfuse.flush()


if __name__ == "__main__":
    raise SystemExit(main())
