"""Compare automated evaluation scores with reviewer-provided labels."""

from collections import defaultdict
from typing import Any

from app.schema.evaluation import (
    EvaluationCalibrationReport,
    MetricCalibrationResult,
)

_ACTIVE_EVALUATOR_VERSION = "llm_judge_hybrid_v3"


def build_evaluation_calibration_report(
    samples: list[dict[str, Any]],
) -> EvaluationCalibrationReport:
    """Calculate score errors and confidence calibration from reviewed queries."""
    metric_errors: dict[str, list[float]] = {
        "faithfulness": [],
        "relevance": [],
        "context_precision": [],
    }
    confidence_pairs: list[tuple[float, bool]] = []

    for sample in samples:
        automated = _as_mapping(sample.get("automated"))
        human = _as_mapping(sample.get("human"))
        if automated.get("evaluator_version") != _ACTIVE_EVALUATOR_VERSION:
            continue
        for metric in metric_errors:
            auto_score = _score(automated.get(metric))
            human_score = _score(human.get(metric))
            if auto_score is not None and human_score is not None:
                metric_errors[metric].append(abs(auto_score - human_score))
        confidence = _score(automated.get("confidence"))
        evaluator_correct = human.get("evaluator_correct")
        if confidence is not None and isinstance(evaluator_correct, bool):
            confidence_pairs.append((confidence, evaluator_correct))

    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for confidence, correct in confidence_pairs:
        bins[min(int(confidence * 10), 9)].append((confidence, correct))
    expected_calibration_error = (
        sum(
            len(bucket)
            / len(confidence_pairs)
            * abs(
                sum(score for score, _ in bucket) / len(bucket)
                - sum(float(correct) for _, correct in bucket) / len(bucket)
            )
            for bucket in bins.values()
        )
        if confidence_pairs
        else None
    )
    brier_score = (
        sum((score - float(correct)) ** 2 for score, correct in confidence_pairs)
        / len(confidence_pairs)
        if confidence_pairs
        else None
    )

    def metric_result(name: str) -> MetricCalibrationResult:
        errors = metric_errors[name]
        return MetricCalibrationResult(
            sample_count=len(errors),
            mean_absolute_error=(sum(errors) / len(errors) if errors else None),
        )

    return EvaluationCalibrationReport(
        reviewed_query_count=sum(
            _as_mapping(sample.get("automated")).get("evaluator_version")
            == _ACTIVE_EVALUATOR_VERSION
            for sample in samples
        ),
        evaluator_version=_ACTIVE_EVALUATOR_VERSION,
        faithfulness=metric_result("faithfulness"),
        relevance=metric_result("relevance"),
        context_precision=metric_result("context_precision"),
        confidence_sample_count=len(confidence_pairs),
        confidence_brier_score=brier_score,
        confidence_expected_calibration_error=expected_calibration_error,
    )


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if 0 <= numeric <= 1 else None
