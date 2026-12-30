import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import httpx
from fastapi.testclient import TestClient

from ingestion.multi_parser import parse_file
from ingestion.oxr import recognize
from ingestion.semantic_chunker import SemanticChunker
from retrieval.bm25_engine import BM25Engine


def scan():
    with fitz.open() as doc:
        page = doc.new_page(width=180, height=120)
        page.insert_text((18, 36), "Bridge inspection")
        return page.get_pixmap().tobytes("png")


def response(payload):
    return httpx.Response(200, json=payload, request=httpx.Request("POST", "http://localhost"))


class OCRTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("OXR_LIVE_TEST") == "1", "Requires a running OXR service")
    def test_live_oxr(self):
        self.assertIn("bridge", recognize(scan(), 1).lower())

    def test_mixed_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.pdf"
            with fitz.open() as doc:
                doc.new_page().insert_text((40, 50), "Digital introduction")
                doc.new_page()
                page = doc.new_page()
                page.insert_image(page.rect, stream=scan())
                doc.save(path)
            with patch("ingestion.multi_parser.recognize", return_value="Bridge") as ocr:
                pages = parse_file(str(path), path.name)
            self.assertEqual([p["metadata"]["page"] for p in pages], [1, 3])
            self.assertEqual(pages[0]["content"], "Digital introduction")
            self.assertEqual(pages[1]["metadata"]["ocr"], "OXR-1.0")
            ocr.assert_called_once()
            self.assertEqual(ocr.call_args.args[1], 3)

    def test_oxr_proxy_opt_in(self):
        payload = {"code": 0, "data": {"result": {"outputs": {"markdown": "ok"}}}}
        for setting, enabled in [("", False), ("1", True)]:
            with patch.dict(os.environ, OXR_TRUST_ENV=setting), patch(
                    "httpx.post", return_value=response(payload)) as post:
                self.assertEqual(recognize(b"image", 1), "ok")
                self.assertIs(post.call_args.kwargs["trust_env"], enabled)

    def test_ocr_network_diagnostics(self):
        with patch("httpx.post", side_effect=httpx.ReadTimeout("private context")):
            with self.assertRaisesRegex(RuntimeError, "timed out on page 2"):
                recognize(b"image", 2)
        request = httpx.Request("POST", "https://example.com")
        with patch("httpx.post", return_value=httpx.Response(503, request=request)):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503 on page 3"):
                recognize(b"image", 3)

    def test_bad_responses(self):
        for payload in ({"code": 1137}, {"code": 0, "data": {}}):
            with patch("httpx.post", return_value=response(payload)), self.assertRaisesRegex(RuntimeError, "page 2"):
                recognize(b"test", 2)

    def test_heading_boundaries(self):
        pages = [{"content": "# First\nBody\n\n# Second\n\nShort note",
                  "metadata": {"source": "scan.md", "type": "text"}}]
        chunks = SemanticChunker().chunk_documents(pages)
        self.assertEqual([c["metadata"]["heading"] for c in chunks], ["First", "Second"])
        self.assertIn("Body", chunks[0]["content"])
        self.assertIn("Short note", chunks[1]["content"])

    def test_symbol_only_corpus(self):
        engine = BM25Engine()
        engine.index_chunks([{"content": "∑ + ∞"}])
        self.assertEqual(engine.search("anything"), [])

    def test_upload_and_restart(self):
        # The application creates relative database paths at import time.
        with tempfile.TemporaryDirectory() as folder:
            original = os.getcwd()
            try:
                os.chdir(folder)
                with patch("core.config_manager.CONFIG_FILE_PATH", str(Path(folder) / "settings.json")), \
                        patch("core.chat_manager.CHAT_FILE_PATH", str(Path(folder) / "chats.json")):
                    self._check_api()
            finally:
                os.chdir(original)

    def _check_api(self):
        from ui import server
        payload = {"code": 0, "data": {"result": {"outputs": {"markdown": "# Bridge inspection"}}}}
        with patch.object(server, "detect_and_store_embedding_dimension"), \
                patch.object(server.adaptive_engine.model_router, "generate_embeddings",
                             return_value=[[1.0, 0.0]]) as embed, \
                patch.dict(os.environ, OXR_BASE_URL="http://localhost:8001/v1/"), \
                patch("httpx.post", return_value=response(payload)) as post:
            with TestClient(server.app) as client:
                def upload(name, content):
                    return client.post("/api/upload", files={"files": (name, content)}).json()

                image = scan()
                result = upload("bridge.png", image)
                self.assertEqual(result["errors"], [])
                trace = result["files"][0]["telemetry"]
                self.assertEqual(trace["spans"][1]["ocr_pages"], 1)
                self.assertEqual(post.call_args.args[0], "http://localhost:8001/v1/parse/sync")
                self.assertEqual(post.call_args.kwargs["data"]["output_formats"], "markdown")
                self.assertEqual(client.get("/api/documents").json()[0]["chunk_count"], 1)
                self.assertTrue(upload("bridge.png", b"replacement")["errors"])
                self.assertEqual(Path("data/documents/bridge.png").read_bytes(), image)
                self.assertTrue(upload("../outside.txt", b"unsafe")["errors"])
                self.assertFalse(Path("data/outside.txt").exists())
                post.side_effect = httpx.ConnectError("offline")
                failed = upload("failed.png", image)
                self.assertIn("OXR", failed["errors"][0])
                trace = failed["files"][0]["telemetry"]
                self.assertEqual(trace["status"], "error")
                self.assertEqual(trace["spans"][-1]["name"], "Parsing and OCR")
                embed.return_value = [[1.0, 0.0, 0.0]]
                self.assertIn("dimension", upload("other.txt", b"other text")["errors"][0])
                self.assertEqual(server.vector_indexer.count(), 1)
                self.assertEqual(len(client.get("/api/documents").json()), 1)
                self.assertFalse(client.get("/api/upload/status").json()["active"])
            server.bm25_engine.index_chunks([])
            with TestClient(server.app):
                self.assertTrue(server.bm25_engine.search("Bridge"))
