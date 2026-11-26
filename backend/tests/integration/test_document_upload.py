from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import document
from app.security.security import get_authenticated_user


class DocumentUploadTests(TestCase):
    def setUp(self):
        self.id = str(UUID(int=1))
        self.contents = b"%PDF fixture"
        self.metrics = {"chunks_created": 2, "content_types": {"text": 2},
                        "image_captions_generated": 0, "embeddings_generated": 2}
        self.row = {"document_id": self.id, "filename": "Market.PDF", "status": "processing",
                    "size_bytes": len(self.contents), **self.metrics}
        app = FastAPI()
        app.include_router(document.router)
        app.dependency_overrides[get_authenticated_user] = lambda: {"user_id": "owner"}
        self.client = self.enterContext(TestClient(app))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        self.enterContext(patch.multiple(document, allowed_file_types=[".pdf"], max_file_size=16, max_file_size_kb=1))
        self.reserve = self.enterContext(patch.object(document, "reserve_document", return_value=(True, False, self.row, [])))
        self.process = self.enterContext(patch.object(document, "process_document"))
        self.complete = self.enterContext(patch.object(document, "mark_document_processed"))
        self.fail = self.enterContext(patch.object(document, "mark_document_failed"))
        self.deactivate = self.enterContext(patch.object(document, "deactivate_document_nodes"))

    def upload(self, filename="Market.PDF", contents=None):
        return self.client.post("/upload", files={"file": (
            filename, self.contents if contents is None else contents, "application/octet-stream",
        )})

    def test_validation_short_circuits_before_reservation(self):
        for name, content, status in (("bad.txt", b"data", 400), ("empty.pdf", b"", 400),
                                      ("large.pdf", b"x" * 17, 413)):
            with self.subTest(name=name):
                self.assertEqual(self.upload(name, content).status_code, status)
        self.assertEqual(self.client.post("/upload").status_code, 422)
        self.reserve.assert_not_called()
        self.process.assert_not_called()

    def test_retry_archives_previous_vectors_and_processes_multipart_bytes(self):
        self.reserve.return_value = (True, True, self.row, ["previous"])

        def process(path, filename, document_id, owner):
            self.assertEqual(Path(path).read_bytes(), self.contents)
            self.assertEqual((filename, document_id, owner), ("Market.PDF", self.id, "owner"))
            self.deactivate.assert_called_once_with(["previous"])
            return self.metrics

        self.process.side_effect = process
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "processed")
        self.assertEqual(response.json()["chunks_created"], 2)
        self.assertFalse(Path(self.process.call_args.args[0]).exists())
        reservation = self.reserve.call_args.kwargs
        self.assertEqual(reservation["content_hash"], sha256(self.contents).hexdigest())
        self.assertEqual(reservation["content_type"], "application/pdf")
        self.assertEqual(reservation["file_data"], self.contents)
        self.complete.assert_called_once_with(self.id, self.metrics, llm_attempts=[])

    def test_duplicate_status_never_processes_file_again(self):
        for status, expected in (("processing", 409), ("failed", 409), ("processed", 200)):
            with self.subTest(status=status):
                self.reserve.return_value = (False, False, {**self.row, "status": status}, [])
                response = self.upload()
                self.assertEqual(response.status_code, expected)
                if expected == 200:
                    self.assertEqual(response.json()["status"], "already_processed")
                    self.assertTrue(response.json()["duplicate"])
        self.process.assert_not_called()
        self.complete.assert_not_called()

    def test_ingestion_failure_removes_partial_vectors_and_marks_failed_even_if_cleanup_raises(self):
        self.process.side_effect = RuntimeError("private provider error")
        self.deactivate.side_effect = RuntimeError("private database error")
        response = self.upload()
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Error occurred while processing the document"})
        self.deactivate.assert_called_once_with([self.id])
        self.fail.assert_called_once_with(self.id, llm_attempts=[])
        self.complete.assert_not_called()
        self.assertFalse(Path(self.process.call_args.args[0]).exists())
