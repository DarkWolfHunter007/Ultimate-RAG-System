import tempfile
import unittest
from pathlib import Path

from benchmarks.ceilings import ceilings, load, report


class CeilingTests(unittest.TestCase):
    def test_formats_duplicates_and_zero_positive_topics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "judgments"
            path.write_text("query-id\tcorpus-id\tscore\nq1\ta\t1\nq1\ta\t1\nq2\tb\t0\n")
            scifact = load(path)
            path.write_text("q1 Q0 a 2\nq2 Q0 b 0\n")
            result = report(scifact, load(path))
        self.assertEqual(result["scifact"]["upper_bounds"]["P_10"], 0.05)
        self.assertEqual(result["trec_rag24"]["upper_bounds"]["recall_100"], 0.5)

    def test_cutoff_and_topic_weighting(self):
        grades = {"a": {"d": 1}, "b": dict.fromkeys("wxyz", 3)}
        metrics = ceilings(grades, 2)
        self.assertEqual(metrics["recall_2"], 0.75)
        self.assertEqual(metrics["map_cut_2"], 0.75)
        self.assertEqual(metrics["ndcg_cut_2"], 1.0)
        with self.assertRaises(ValueError):
            ceilings(grades, 0)
