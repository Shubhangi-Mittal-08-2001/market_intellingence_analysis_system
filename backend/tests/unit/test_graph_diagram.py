from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from app.service.orchestration import graph_diagram


class GraphDiagramTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "diagrams"
        self.enterContext(patch.object(graph_diagram, "_DIAGRAM_DIRECTORY", self.directory))
        self.enterContext(patch.dict("os.environ", {"LANGGRAPH_RENDER_DIAGRAMS": "true"}))
        self.build = self.enterContext(patch.object(graph_diagram, "build_specialist_workflow"))
        self.graph = self.build.return_value.get_graph.return_value

    def test_exports_mermaid_and_png_to_configured_directory(self):
        self.graph.draw_mermaid.return_value = "graph TD; planner --> execution_node"
        self.graph.draw_mermaid_png.return_value = b"fixture png"
        graph_diagram.export_graph_diagrams()
        self.assertIn("planner --> execution_node", (self.directory / "specialist_workflow.mmd").read_text())
        self.assertEqual((self.directory / "specialist_workflow.png").read_bytes(), b"fixture png")
        self.graph.draw_mermaid_png.assert_called_once_with(max_retries=0)

    def test_render_failure_preserves_source_and_build_failure_skips_render(self):
        self.graph.draw_mermaid.return_value = "graph TD"
        self.graph.draw_mermaid_png.side_effect = RuntimeError("renderer offline")
        with self.assertLogs(graph_diagram.logger, level="WARNING"):
            graph_diagram.export_graph_diagrams()
        self.assertTrue((self.directory / "specialist_workflow.mmd").is_file())
        self.assertFalse((self.directory / "specialist_workflow.png").exists())
        self.graph.draw_mermaid_png.reset_mock()
        self.build.side_effect = RuntimeError("graph failed")
        with self.assertLogs(graph_diagram.logger, level="WARNING"):
            graph_diagram.export_graph_diagrams()
        self.graph.draw_mermaid_png.assert_not_called()

    def test_disabled_export_does_not_build_graph(self):
        with patch.dict("os.environ", {"LANGGRAPH_RENDER_DIAGRAMS": "false"}):
            graph_diagram.export_graph_diagrams()
        self.build.assert_not_called()
        self.assertFalse(self.directory.exists())
