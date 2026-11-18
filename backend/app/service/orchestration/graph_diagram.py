"""Render compiled LangGraph graphs to local PNG images."""

import logging
from pathlib import Path
import re
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)

_DIAGRAM_DIRECTORY = Path(__file__).resolve().parents[3] / "graph_diagrams"
_DIAGRAM_NAME_PATTERN = re.compile(r"[a-z0-9_]+\Z")
_GENERATED_DIAGRAMS: set[str] = set()
_DIAGRAM_LOCK = Lock()


def save_langgraph_png(graph: Any, diagram_name: str) -> None:
    """Render a compiled graph to PNG once per process using local rendering."""
    if not _DIAGRAM_NAME_PATTERN.fullmatch(diagram_name):
        raise ValueError(
            "Diagram names must contain lowercase letters and underscores."
        )

    with _DIAGRAM_LOCK:
        if diagram_name in _GENERATED_DIAGRAMS:
            return

        output_path = _DIAGRAM_DIRECTORY / f"{diagram_name}.png"
        try:
            graph_image = graph.get_graph().draw_mermaid_png()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("wb") as image_file:
                image_file.write(graph_image)
        except OSError:
            logger.exception(
                "Could not save LangGraph diagram name=%s path=%s.",
                diagram_name,
                output_path,
            )
            return

        _GENERATED_DIAGRAMS.add(diagram_name)
        logger.info(
            "Saved LangGraph PNG name=%s path=%s.",
            diagram_name,
            output_path,
        )
