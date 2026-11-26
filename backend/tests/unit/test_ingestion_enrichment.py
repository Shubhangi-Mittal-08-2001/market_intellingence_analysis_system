import base64
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.service.ingestion import captioning, table_processing


def model_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class TableEnrichmentTests(TestCase):
    def setUp(self):
        self.table = "| Segment | Share |\n| --- | --- |\n| Retail | 30% |"
        client = Mock()
        self.prompt = client.get_prompt.return_value
        self.prompt.compile.side_effect = lambda *, table_md: [{"role": "user", "content": table_md}]
        self.enterContext(patch.object(table_processing, "get_client", return_value=client))
        self.complete = self.enterContext(patch.object(table_processing, "chat_completion"))
        self.span = Mock()
        self.enterContext(patch.object(table_processing, "observation", return_value=nullcontext(self.span)))

    def test_node_preserves_raw_table_and_page_metadata(self):
        self.complete.return_value = model_response(" Retail represents 30%. ")
        node, = table_processing.build_nodes_from_tables("Market.pdf", [self.table], {"page_number": 3, "table_index": 7})
        self.assertEqual(node.text, f"Table Summary:\nRetail represents 30%.\n\nOriginal Table:\n{self.table}")
        self.assertEqual(node.metadata, {"page_number": 3, "table_index": 7, "source": "Market.pdf", "content_type": "table_summary"})
        self.assertTrue(self.complete.call_args.kwargs["prefer_ollama"])
        self.assertEqual(self.span.update.call_args.kwargs["output"]["summary"], "Retail represents 30%.")

    def test_content_policy_falls_back_to_headers_and_empty_summary_fails(self):
        self.complete.side_effect = RuntimeError("content_filter")
        self.assertEqual(table_processing.summarize_table(self.table), "Table containing data with columns: Segment, Share")
        self.assertEqual(table_processing.summarize_table("One line"), "Table with structured data")
        self.complete.side_effect = None
        self.complete.return_value = model_response(" ")
        with self.assertRaisesRegex(RuntimeError, "empty table summary"):
            table_processing.summarize_table(self.table)

    def test_invalid_prompt_prevents_provider_request(self):
        self.prompt.compile.side_effect = None
        self.prompt.compile.return_value = [{"role": "system", "content": self.table}]
        with self.assertRaisesRegex(RuntimeError, "prompt is unavailable") as raised:
            table_processing.summarize_table(self.table)
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.complete.assert_not_called()


class ImageCaptionTests(TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.image = directory / "chart.JPG"
        self.image.write_bytes(b"fixture-image")
        self.enterContext(patch.object(captioning, "load_dotenv"))
        self.client = self.enterContext(patch.object(captioning, "get_client"))
        self.prompt = self.client.return_value.get_prompt.return_value
        self.complete = self.enterContext(patch.object(captioning, "chat_completion"))
        self.span = Mock()
        self.enterContext(patch.object(captioning, "observation", return_value=nullcontext(self.span)))

    def test_managed_prompt_adds_image_bytes_only_to_final_user_message(self):
        self.prompt.compile.return_value = [
            {"role": "system", "content": "Describe only the chart."},
            {"role": "user", "content": "Summarize the trend."},
        ]
        self.complete.return_value = model_response("  Sales rose. ")
        self.assertEqual(captioning.generate_caption(str(self.image)), "Sales rose.")
        options = self.complete.call_args.kwargs
        self.assertTrue(options["vision"])
        self.assertTrue(options["prefer_ollama"])
        system, user = options["messages"]
        self.assertEqual(system["content"], "Describe only the chart.")
        text, image = user["content"]
        self.assertEqual(text, {"type": "text", "text": "Summarize the trend."})
        header, payload = image["image_url"]["url"].split(",", 1)
        self.assertEqual(header, "data:image/jpeg;base64")
        self.assertEqual(base64.b64decode(payload), b"fixture-image")

    def test_custom_prompt_skips_prompt_store_and_empty_caption_raises(self):
        self.complete.return_value = model_response(None)
        with self.assertRaisesRegex(RuntimeError, "empty image caption"):
            captioning.generate_caption(str(self.image), prompt="Chart caption")
        self.client.assert_not_called()

    def test_invalid_managed_prompt_stops_before_reading_image(self):
        self.prompt.compile.return_value = [{"role": "system", "content": "Instructions only"}]
        with self.assertRaisesRegex(RuntimeError, "prompt is unavailable"):
            captioning.generate_caption("missing.jpg")
        self.complete.assert_not_called()
