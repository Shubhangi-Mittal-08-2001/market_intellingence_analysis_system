from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from llama_index.core.schema import TextNode
from sqlalchemy.dialects import postgresql

from app.service.ingestion import document_processing as processing


class IngestionPipelineTests(TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = directory / "market.pdf"
        self.path.write_bytes(b"fixture")
        self.parser = self.enterContext(patch.object(processing, "LlamaParse"))
        self.enterContext(patch.dict("os.environ", {"LLAMA_CLOUD_API_KEY": "fixture-key"}))
        self.embed = Mock()
        self.embed.get_text_embedding_batch.side_effect = lambda texts: [[0.1, 0.2] for _ in texts]
        self.chunker = Mock()
        self.enterContext(patch.multiple(
            processing, _embed_model=None, _semantic_chunker=None, embedding_batch_size=2, embedding_dimension=2,
        ))
        self.enterContext(patch.object(processing, "get_embedding_model", return_value=self.embed))
        self.chunk_factory = self.enterContext(patch.object(processing, "SemanticChunker", return_value=self.chunker))
        self.table = self.enterContext(patch.object(processing, "build_nodes_from_tables"))
        self.images = self.enterContext(patch.object(processing, "extract_images_from_document", return_value=[]))
        self.caption = self.enterContext(patch.object(processing, "generate_caption"))
        self.store = self.enterContext(patch.object(processing, "create_vector_store"))
        self.enterContext(patch.object(processing.StorageContext, "from_defaults"))
        self.index = self.enterContext(patch.object(processing, "VectorStoreIndex"))
        self.enterContext(patch.object(processing, "observation", side_effect=lambda *a, **kw: nullcontext(Mock())))

    def test_parses_extracts_embeds_and_inserts_all_content_types(self):
        table = "| Segment | Share |\n| --- | --- |\n| Retail | 30% |"
        self.parser.return_value.load_data.return_value = [
            SimpleNamespace(text="Demand increased.\n" + table),
            SimpleNamespace(text="   "),
            SimpleNamespace(text="Supply was stable."),
        ]
        self.table.return_value = [TextNode(text="Retail has 30% share.", metadata={"content_type": "table"})]
        self.chunker.process.return_value = [TextNode(text="Demand and supply.", metadata={"content_type": "text"})]
        self.images.return_value = [{"path": "fixture.png", "page": 0, "image_index": 1}]
        self.caption.return_value = "Chart shows growth."

        result = processing.process_document(str(self.path), "Market.PDF", "doc-1", "owner")
        self.assertEqual(result["content_types"], {"table": 1, "text": 1, "image_caption": 1})
        self.assertEqual(result["pages_processed"], 2)
        self.assertEqual(result["tables_processed"], 1)
        self.assertEqual(result["embeddings_generated"], 3)
        self.assertEqual(result["image_caption_previews"][0]["page_number"], 1)
        self.assertEqual([page["page_number"] for page in result["page_previews"]], [1, 3])
        self.assertEqual(self.table.call_args.kwargs["table_markdowns"], [table])
        chunk_input = self.chunker.process.call_args.kwargs["text"]
        self.assertIn("Supply was stable", chunk_input)
        self.assertNotIn("| Retail", chunk_input)
        inserted, = self.index.return_value.insert_nodes.call_args.args
        for node in inserted:
            self.assertEqual(node.metadata["user_id"], "owner")
            self.assertEqual(node.metadata["document_id"], "doc-1")
            self.assertEqual(node.ref_doc_id, "doc-1")
            self.assertEqual(node.embedding, [0.1, 0.2])
            self.assertIn("user_id", node.excluded_embed_metadata_keys)
        self.assertEqual([len(call.args[0]) for call in self.embed.get_text_embedding_batch.call_args_list], [2, 1])
        processing.initialize_services()
        self.chunk_factory.assert_called_once()

    def test_parser_failure_and_empty_content_do_not_index(self):
        for pages, error in (([], "No content returned"), ([SimpleNamespace(text=" ")], "Parsed document is empty")):
            with self.subTest(error=error):
                self.parser.return_value.load_data.return_value = pages
                with self.assertRaisesRegex(ValueError, error):
                    processing.process_document(str(self.path))
        self.parser.return_value.load_data.return_value = [SimpleNamespace(text="No usable chunks")]
        self.chunker.process.return_value = []
        with self.assertRaisesRegex(ValueError, "No indexable"):
            processing.process_document(str(self.path))
        self.store.assert_not_called()

    def test_embedding_shape_errors_prevent_persistence(self):
        self.parser.return_value.load_data.return_value = [SimpleNamespace(text="Market demand")]
        self.chunker.process.return_value = [TextNode(text="Market demand")]
        for output, error, message in (
            ([], RuntimeError, "different number"),
            ([[0.1]], ValueError, "dimension does not match"),
        ):
            with self.subTest(output=output):
                self.embed.get_text_embedding_batch.side_effect = None
                self.embed.get_text_embedding_batch.return_value = output
                with self.assertRaisesRegex(error, message):
                    processing.process_document(str(self.path))
        self.store.assert_not_called()

    def test_archiving_vectors_deduplicates_ids_and_only_updates_active_rows(self):
        self.assertEqual(processing.deactivate_document_nodes([]), 0)
        self.store.assert_not_called()
        store = self.store.return_value
        store._table_class.__table__ = SimpleNamespace(schema=None, name="market nodes")
        store.client.dialect = postgresql.dialect()
        connection = Mock()
        store.client.begin.return_value = nullcontext(connection)
        connection.execute.return_value.rowcount = 3
        self.assertEqual(processing.deactivate_document_nodes(["old", "old", "older"]), 3)
        statement, bound = connection.execute.call_args.args
        self.assertIn('UPDATE public."market nodes"', str(statement))
        self.assertIn("WHERE active_status IS TRUE", str(statement))
        self.assertIn("POSTCOMPILE_document_ids", str(statement))
        self.assertEqual(bound, {"document_ids": ["old", "older"]})
