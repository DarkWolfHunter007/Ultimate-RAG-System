"""TREC RAG 2024 candidate experiment. Keep the supplied order as the prior.

Run with python tests/benchmarks/trec_candidate.py data/benchmarks/trec
after prepare.sh trec. Only original rank, question and passage text are used
for scoring. The fixed 20 and 100 cutoffs match trec_run.py.
"""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import pytrec_eval


STOP = frozenset("""
a an and are as at be by can could did do does for from had has have how i in
is it its me my of on or should that the their there these this to was were
what when where which who why will with would you your
""".split())
WORD = re.compile(r"\w+")


def tokens(text):
    return [s for s in WORD.findall(text.casefold()) if s not in STOP]


def rank(query, docs):
    terms = tokens(query)
    if len(terms) < 2:
        return docs
    words = set(terms)
    pairs = set(zip(terms, terms[1:]))

    def boosted(item):
        index, doc = item
        passage = tokens(doc["text"])
        hits = len(words.intersection(passage))
        lead_hits = len(words.intersection(passage[:80]))
        phrase_hits = len(pairs.intersection(zip(passage, passage[1:])))
        evidence = (0.40 * hits / len(words) + 0.25 * lead_hits / len(words)
                    + 0.35 * phrase_hits / len(pairs))
        return (1 + evidence) / (index + 11)

    # The strongest possible boost is 2x. No candidate beyond 210 can
    # displace a top-100 candidate even if all top-100 boosts are zero.
    top = sorted(enumerate(docs[:210]), key=boosted, reverse=True)
    return [d for _, d in top]


def evaluate(root):
    runs = {"supplied_order": {}, "rank_and_phrase": {}}
    with (root / "candidates.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["qid"]
            docs = row["top1000"]
            if qid in runs["supplied_order"] or len(docs) < 100:
                raise ValueError(f"Invalid pool for {qid}")
            for key, ranked in [("supplied_order", docs), ("rank_and_phrase", rank(row["query"], docs))]:
                runs[key][qid] = {d["docid"]: float(100-i) for i, d in enumerate(ranked[:100])}
    qrels = defaultdict(dict)
    with (root / "qrels.txt").open() as stream:
        for line in stream:
            qid, _, did, score = line.split()
            qrels[qid][did] = int(score)
    if len(qrels) != 301 or set(qrels) != set(runs["supplied_order"]):
        raise ValueError("Incomplete RAG24 evaluation")
    scorer = pytrec_eval.RelevanceEvaluator(dict(qrels), {"ndcg_cut.20,100", "recall.100"})
    report = {"topics": len(qrels), "judgments": sum(map(len, qrels.values()))}
    for name, run in runs.items():
        values = scorer.evaluate(run)
        report[name] = {metric: round(sum(row[metric] for row in values.values()) / len(qrels), 5)
                        for metric in next(iter(values.values()))}
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
