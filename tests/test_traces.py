import unittest

from analytics.telemetry_logger import TelemetryLogger
from retrieval.hybrid_fusion import apply_mmr


class TraceTests(unittest.TestCase):
    def test_snapshot_and_error_redaction(self):
        trace = TelemetryLogger()
        self.assertTrue(trace.query_id)
        self.assertNotEqual(trace.query_id, TelemetryLogger().query_id)
        old = trace.get_waterfall()
        with self.assertRaises(ValueError):
            with trace.stage("Provider"):
                raise ValueError("sensitive text")
        final = trace.get_waterfall()
        self.assertEqual(old["spans"], [])
        self.assertNotIn("sensitive text", str(final))
        self.assertEqual(final["status"], "error")
        self.assertGreaterEqual(final["spans"][0]["start_ms"], 0)

    def test_reranker_order_survives_diversity(self):
        candidates = [dict(content=text, score=raw, rerank_score=reranked)
                      for text, raw, reranked in [("alpha", .8, 8), ("bravo", .1, 6), ("zulu", 1, -3)]]
        self.assertEqual(apply_mmr(candidates, 2), candidates[:2])
        self.assertEqual(apply_mmr(candidates, 2, 1), candidates[:2])
