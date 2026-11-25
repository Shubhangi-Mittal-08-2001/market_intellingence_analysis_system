"""Competitor Intelligence specialist agent entry point."""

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
    "competitor positioning and market position, target customers, product "
    "capabilities, funding, roadmaps, go-to-market evidence, "
    "strengths, weaknesses, and supported company-specific growth signals"
)


@lru_cache(maxsize=1)
def _get_workflow() -> Any:
    """Compile this agent graph only after ReAct selects the agent."""
    return build_specialist_workflow()


def run_competitor_intelligence(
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
    """Run competitor analysis with upstream findings and shared evidence."""
    specialist_task = SpecialistTask.model_validate(task)
    if specialist_task.agent != "competitor_intelligence":
        raise ValueError("Competitor agent received an incompatible task.")
    logger.info("Starting competitor intelligence workflow.")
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
        "Competitor intelligence workflow completed status=%s.",
        finding["status"],
    )
    return finding
