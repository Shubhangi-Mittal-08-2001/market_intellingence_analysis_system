"""Pricing Intelligence specialist entry point."""

import logging
from functools import lru_cache
from typing import Any

from app.schema.agent_orchestration import SpecialistTask
from app.schema.retrieval import RetrievedEvidence
from app.service.agents.specialist_workflow import (
    build_specialist_workflow,
    run_specialist_workflow,
)

logger = logging.getLogger(__name__)
_FOCUS = (
    "competitor and product pricing models, pricing tiers, listed prices, "
    "target customer segments, pricing strategy labels, and stated update "
    "dates. Compare prices only when products, tiers, currencies, billing "
    "periods, and customer segments are comparable. Explain source-backed "
    "pricing differences and risks; make recommendations conditional on "
    "available evidence. Do not infer willingness to pay, elasticity, "
    "discounts, costs, margins, or price changes that sources do not report."
)


@lru_cache(maxsize=1)
def _get_workflow() -> Any:
    """Compile this agent graph only after ReAct selects the agent."""
    return build_specialist_workflow()


def run_pricing_analysis(
    task: dict[str, Any],
    query: str,
    user_id: str,
    top_k: int,
    evidence: list[RetrievedEvidence],
    prior_findings: list[dict[str, Any]],
    initial_retrieval_methods: list[str] | None = None,
    request_deadline: float | None = None,
    document_ids: list[str] | None = None,
    session_summary: str = "",
) -> dict[str, Any]:
    """Analyze pricing evidence using the shared specialist loop and context."""
    specialist_task = SpecialistTask.model_validate(task)
    if specialist_task.agent != "pricing_analysis":
        raise ValueError("Pricing agent received an incompatible task.")
    logger.info("Starting pricing analysis workflow.")
    finding = run_specialist_workflow(
        _get_workflow(),
        focus=_FOCUS,
        task=specialist_task.model_dump(),
        query=query,
        user_id=user_id,
        top_k=top_k,
        evidence=evidence,
        prior_findings=prior_findings,
        initial_retrieval_methods=initial_retrieval_methods,
        request_deadline=request_deadline,
        document_ids=document_ids,
        session_summary=session_summary,
    )
    logger.info(
        "Pricing analysis workflow completed status=%s.",
        finding["status"],
    )
    return finding
