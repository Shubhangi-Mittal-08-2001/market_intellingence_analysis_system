"""Export LangGraph diagrams during application startup."""

import logging
import os
from pathlib import Path

from app.service.agents.specialist_workflow import build_specialist_workflow

logger = logging.getLogger(__name__)

_DIAGRAM_DIRECTORY = Path(__file__).resolve().parents[3] / "graph_diagrams"


def export_graph_diagrams() -> None:
    """Write the shared specialist graph as Mermaid source and a PNG preview."""
    if os.environ.get("LANGGRAPH_RENDER_DIAGRAMS", "true").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return

    source_path = _DIAGRAM_DIRECTORY / "specialist_workflow.mmd"
    try:
        graph = build_specialist_workflow().get_graph()
        _DIAGRAM_DIRECTORY.mkdir(parents=True, exist_ok=True)
        source_path.write_text(graph.draw_mermaid(), encoding="utf-8")
    except Exception as error:
        logger.warning("Could not export LangGraph source to %s: %s", source_path, error)
        return
    logger.info("Saved LangGraph Mermaid source to %s.", source_path)

    png_path = source_path.with_suffix(".png")
    try:
        png_path.write_bytes(graph.draw_mermaid_png(max_retries=0))
    except Exception as error:
        logger.warning("Could not render LangGraph PNG to %s: %s", png_path, error)
        return
    logger.info("Saved LangGraph PNG to %s.", png_path)
