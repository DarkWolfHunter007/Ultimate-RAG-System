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
                self.assertEqual(upload("bridge.png", image)["errors"], [])
                self.assertEqual(post.call_args.args[0], "http://localhost:8001/v1/parse/sync")
                self.assertEqual(post.call_args.kwargs["data"]["output_formats"], "markdown")
                self.assertEqual(client.get("/api/documents").json()[0]["chunk_count"], 1)
                self.assertTrue(upload("bridge.png", b"replacement")["errors"])
                self.assertEqual(Path("data/documents/bridge.png").read_bytes(), image)
                self.assertTrue(upload("../outside.txt", b"unsafe")["errors"])
                self.assertFalse(Path("data/outside.txt").exists())
                post.side_effect = httpx.ConnectError("offline")
                self.assertIn("OXR", upload("failed.png", image)["errors"][0])
                embed.return_value = [[1.0, 0.0, 0.0]]
                self.assertIn("dimension", upload("other.txt", b"other text")["errors"][0])
                self.assertEqual(server.vector_indexer.count(), 1)
                self.assertEqual(len(client.get("/api/documents").json()), 1)
                self.assertFalse(client.get("/api/upload/status").json()["active"])
            server.bm25_engine.index_chunks([])
            with TestClient(server.app):
                self.assertTrue(server.bm25_engine.search("Bridge"))
