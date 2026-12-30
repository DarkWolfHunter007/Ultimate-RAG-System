import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval_harness import evaluate
from retrieval.hybrid_fusion import fuse_rrf
from retrieval.bm25_engine import BM25Engine

ROOT = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def test_labels_require_correct_page_and_evidence(self):
        case = dict(query="Find marker", source="guide.pdf", page=2, evidence="Marker XY")
        a = {"metadata": {"source": "guide.pdf", "page": 1}, "content": "Marker XY"}
        b = {"metadata": {"source": "guide.pdf", "page": 2}, "content": "Marker ZZ"}
        good = {**b, "content": "marker\nXY"}
        result = {"contexts": [a, b, good], "telemetry": {"spans": []}}
        self.assertEqual(evaluate([case], [result], 2)["hit_at_k"], 0)
        self.assertAlmostEqual(evaluate([case], [result], 3)["mrr_at_k"], 1/3)

    def test_fusion_extremes(self):
        a = dict(chunk_id="a", metadata={}, content="one", score=1)
        b = dict(a, chunk_id="b")
        for alpha, expected in [(0, "b"), (1, "a")]:
            self.assertEqual([c["chunk_id"] for c in fuse_rrf([a], [b], alpha)], [expected])

    def test_no_article_only_match(self):
        bm = BM25Engine()
        bm.index_chunks([{"chunk_id":"a", "content":"The bridge"}])
        self.assertEqual(bm.search("Who signed the report?"), [])

    def test_server_in_isolated_directory(self):
        # Isolate import-time Chroma, chat and config state from any installed app.
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True, cwd=tmp)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient
    import core.config_manager
    import core.chat_manager
    core.config_manager.CONFIG_FILE_PATH = "data/settings.json"
    core.chat_manager.CHAT_FILE_PATH = "data/chats.json"
    import dev_server
    from ui import server
    engine = server.adaptive_engine
    router = engine.model_router
    assert server.config_mgr is engine.config_mgr is router.config_mgr
    with patch.object(server, "detect_and_store_embedding_dimension"), TestClient(dev_server.app) as client:
        assert "Local tracing active" in client.get("/diagnostics").text
        assert 'href="/diagnostics"' in client.get("/").text
        settings = client.post("/api/config", json={"openrouter_api_key":"private-test-value",
            "llm_model":"llama3.2","provider":"ollama","hybrid_alpha":0})
        assert settings.status_code == 200 and "private-test-value" not in settings.text
        assert router.config_mgr.get_config().provider == "ollama"
        assert client.post("/api/config", json={"hybrid_alpha":2}).status_code == 422
        assert client.post("/api/query", json={"query":"x","chat_id":"missing"}).status_code == 404
        with patch.object(router, "_call_openrouter_embeddings", return_value=[[1.,0.]]) as mock:
            for name, text in [("notes.txt",b"Cabinet D9 contains AX71."), ("other.txt",b"Station rainfall")]:
                uploaded = client.post("/api/upload", files={"files": (name,text)}).json()
                assert not uploaded["errors"]
                trace = uploaded["files"][0]["telemetry"]
                assert trace["status"] == "ok" and trace["spans"][3]["dimensions"] == 2
            assert mock.await_count == 2
        assert client.post("/api/config",json={"embedding_model":"nomic-embed-text"}).status_code == 409
        req = {"query":"AX71", "chat_id":client.post("/api/chats").json()["id"]}
        with patch.object(router, "generate_embeddings", side_effect=AssertionError("unexpected embeddings")):
            hits = client.post("/api/retrieve", json=req).json()["contexts"]
            assert len(hits) == 1 and hits[0]["metadata"]["source"] == "notes.txt"
        with patch.object(router, "generate_completion",return_value={"content":"Cabinet D9 contains AX71."}):
            stream = client.post("/api/query/stream",json=req).text
            assert '"type": "result"' in stream and "[DONE]" in stream
            events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: {")]
            initial, final = events[0]["telemetry"], events[-1]["result"]["telemetry"]
            assert initial["query_id"] == final["query_id"] and len(initial["spans"]) < len(final["spans"])
            assert final["spans"][-1]["name"] == "LLM synthesis"
            assert client.get("/api/chats/"+req["chat_id"]).json()["messages"][-1]["telemetry"] == final
        with patch.object(router,"generate_completion",side_effect=RuntimeError("offline")):
            failure = client.post("/api/query",json=req)
            assert failure.status_code == 502
            trace = failure.json()["telemetry"]
            assert trace["status"] == "error" and trace["spans"][-1]["name"] == "LLM synthesis"
            assert "private-test-value" not in failure.text
            failed_stream = client.post("/api/query/stream",json=req).text
            assert '"type": "error"' in failed_stream and '"status": "error"' in failed_stream
        assert len(client.get("/api/chats/"+req["chat_id"]).json()["messages"]) == 2
        with patch.object(router, "generate_embeddings",return_value=[[1.,0.]]), patch.object(
                router,"generate_completion",return_value={"content":"AX71"}):
            client.post("/api/config",json={"hybrid_alpha":0.5})
            hits = client.post("/api/retrieve",json=req).json()["contexts"]
            assert hits[0]["sparse_rank"] == 1 and hits[0]["dense_rank"]
        with patch.object(router, "generate_embeddings",side_effect=RuntimeError("offline")), patch.object(
                router,"generate_completion",return_value={"content":"AX71"}):
            trace = client.post("/api/retrieve",json=req).json()["telemetry"]
            assert trace["status"] == "fallback"
            assert any(s["name"] == "BM25 fallback" for s in trace["spans"])
            assert any(s["name"] == "Query embeddings" and s["failed"] == 1 for s in trace["spans"])
            assert "AX71" not in json.dumps(trace)
            client.post("/api/config", json={"hybrid_alpha":1})
            failure = client.post("/api/retrieve",json=req)
            assert failure.status_code == 502 and failure.json()["telemetry"]["status"] == "error"
    assert "/api/retrieve" not in server.app.openapi()["paths"]
