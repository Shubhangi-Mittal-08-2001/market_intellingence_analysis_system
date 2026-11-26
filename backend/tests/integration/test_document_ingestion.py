from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

import pymupdf
from llama_index.core.embeddings import MockEmbedding

from app.service.ingestion.image_extraction import extract_images_from_document
from app.service.ingestion.semantic_chunking import SemanticChunker


class DocumentIngestionTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
        pixmap.clear_with(127)
        self.png = pixmap.tobytes("png")

    def test_pdf_image_retains_zero_based_page_position(self):
        path = self.directory / "market.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page()
            page = pdf.new_page()
            page.insert_image(pymupdf.Rect(0, 0, 100, 100), stream=self.png)
            pdf.save(path)
        images = extract_images_from_document(str(path), str(self.directory))
        self.assertEqual(len(images), 1)
        self.assertEqual((images[0]["page"], images[0]["image_index"]), (1, 0))
        extracted = pymupdf.Pixmap(images[0]["path"])
        self.assertEqual((extracted.width, extracted.height), (4, 4))

    def test_pdf_without_images_returns_empty_list(self):
        path = self.directory / "plain.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "Market findings")
            pdf.save(path)
        self.assertEqual(extract_images_from_document(str(path), str(self.directory)), [])

    def test_office_images_are_extracted_from_the_format_specific_directory(self):
        for extension, media in (("docx", "word"), ("xlsx", "xl")):
            with self.subTest(extension=extension):
                path = self.directory / f"market.{extension}"
                with ZipFile(path, "w") as archive:
                    archive.writestr(f"{media}/media/", "")
                    archive.writestr(f"{media}/media/image.PNG", self.png)
                    archive.writestr("docProps/thumbnail.png", self.png)
                images = extract_images_from_document(str(path), str(self.directory))
                self.assertEqual(len(images), 1)
                self.assertIsNone(images[0]["page"])
                self.assertEqual(images[0]["image_index"], 0)
                self.assertEqual(Path(images[0]["path"]).read_bytes(), self.png)
        self.assertEqual(extract_images_from_document("unsupported.txt", str(self.directory)), [])

    def test_semantic_chunks_preserve_document_metadata(self):
        chunker = SemanticChunker(MockEmbedding(embed_dim=4))
        self.assertEqual(chunker.process("   "), [])
        nodes = chunker.process("Sales grew in June. Demand rose in July.", {"page_number": 3})
        self.assertTrue(nodes)
        self.assertIn("Sales grew in June.", " ".join(node.text for node in nodes))
        for node in nodes:
            self.assertEqual(node.metadata["page_number"], 3)
            self.assertEqual(node.metadata["content_type"], "text")
