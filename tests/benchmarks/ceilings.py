"""Upper bounds from all judgments, independent of the system's retrieved candidates.

Run python tests/benchmarks/ceilings.py SCIFACT_TEST_TSV TREC_QRELS_TXT
Grades above zero count as relevant. Each topic gets equal weight.
"""
import argparse
import json
from pathlib import Path
from statistics import mean


def load(path):
    judgments = {}
    with path.open(encoding="utf-8") as rows:
        for number, line in enumerate(rows, 1):
            fields = line.split()
            if not fields or fields == ["query-id", "corpus-id", "score"]:
                continue
            if len(fields) not in (3, 4):
                raise ValueError(f"Invalid judgment at {path} line {number}")
            topic, doc, grade = fields[0], fields[-2], int(fields[-1])
            judgments.setdefault(topic, {})[doc] = grade
    if not judgments:
        raise ValueError(f"No judgments in {path}")
    return judgments


def ceilings(judgments, k):
    """An ideal order puts min(k, R) positives first, sorted by descending grade."""
    if k < 1 or not judgments:
        raise ValueError("Provide judgments and a positive cutoff")
    counts = [sum(g > 0 for g in docs.values()) for docs in judgments.values()]
    # trec_eval map_cut divides by all relevant docs, including those beyond k.
    recall = mean(min(k, n) / n if n else 0.0 for n in counts)
    return {f"P_{k}": mean(min(k, n) / k for n in counts),
            f"recall_{k}": recall, f"map_cut_{k}": recall,
            f"ndcg_cut_{k}": mean(float(n > 0) for n in counts)}


def report(scifact, trec):
    metrics = ceilings(trec, 100)
    return {"scifact": {"topics": len(scifact), "upper_bounds": ceilings(scifact, 10)},
            "trec_rag24": {"topics": len(trec), "upper_bounds": {
                "ndcg_cut_20": ceilings(trec, 20)["ndcg_cut_20"],
                "ndcg_cut_100": metrics["ndcg_cut_100"], "recall_100": metrics["recall_100"]}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scifact", type=Path)
    parser.add_argument("trec", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(load(args.scifact), load(args.trec)), indent=2))
