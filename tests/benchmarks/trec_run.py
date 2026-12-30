"""Rerank the LDI-lab RAG24 test pools and evaluate with the track UMBRELA labels."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytrec_eval

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from retrieval.bm25_engine import BM25Engine


def main(root):
    qrels = defaultdict(dict)
    with (root / "qrels.txt").open() as lines:
        for line in lines:
            qid, _, did, grade = line.split()
            qrels[qid][did] = int(grade)
    evaluator = pytrec_eval.RelevanceEvaluator(dict(qrels), {"ndcg_cut.20,100", "recall.100"})
    runs = {"supplied_order": {}, "local_bm25": {}}
    with (root / "candidates.jsonl").open() as lines:
        for line in lines:
            case = json.loads(line)
            qid = case["qid"]
            if qid not in qrels:
                continue
            docs = [{"chunk_id":d["docid"], "content":d["text"]} for d in case["top1000"]]
            bm = BM25Engine()
            bm.index_chunks(docs)
            hits = bm.search(case["query"], 100)
            for name, ranked in (("supplied_order", docs), ("local_bm25", hits)):
                runs[name][qid] = {d["chunk_id"]:float(100-i) for i,d in enumerate(ranked[:100])}
            if len(runs["local_bm25"]) % 25 == 0:
                print(len(runs["local_bm25"]), flush=True)
    if set(qrels) != set(runs["local_bm25"]):
        raise ValueError("Incomplete RAG24 topic coverage")
    report = {"topics":len(qrels), "judgments":sum(map(len,qrels.values()))}
    for name, run in runs.items():
        result = evaluator.evaluate(run)
        report[name] = {metric: round(sum(row[metric] for row in result.values())/len(qrels), 5)
                        for metric in next(iter(result.values()))}
    print(report)
    (root/"trec-report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
