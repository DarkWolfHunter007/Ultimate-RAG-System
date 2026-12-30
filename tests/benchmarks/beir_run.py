"""BEIR test split. Document-level retrieval, no LLM query rewriting."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytrec_eval
from models import Model

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from retrieval.bm25_engine import BM25Engine
from retrieval.hybrid_fusion import apply_mmr, fuse_rrf


def load(path):
    def rows(name):
        with (path / name).open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
    docs = [{"chunk_id": row["_id"], "metadata": {},
             "content": (row.get("title", "") + " " + row["text"]).strip()}
            for row in rows("corpus.jsonl")]
    qrels = {}
    with (path / "qrels/test.tsv").open() as f:
        for qid, did, score in list(csv.reader(f, delimiter="\t"))[1:]:
            qrels.setdefault(qid, {})[did] = int(score)
    questions = {row["_id"]:row["text"] for row in rows("queries.jsonl") if row["_id"] in qrels}
    if set(questions) != set(qrels) or not qrels:
        raise ValueError("Incomplete test split.")
    return docs, questions, qrels


def score(qrels, results):
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10", "map_cut.10", "P.10"})
    values = evaluator.evaluate(results)
    if set(values) != set(qrels):
        raise ValueError("Missing query scores")
    return {metric: round(sum(v[metric] for v in values.values())/len(qrels), 5)
            for metric in next(iter(values.values()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--reuse", action="store_true", help="Only with unchanged inputs and model files")
    args = parser.parse_args()
    root = args.root
    docs, questions, qrels = load(root / args.dataset)
    print(len(docs), len(questions), flush=True)
    cache = root / (args.dataset + "-cosine.npy")
    if args.reuse and cache.exists():
        cosine = np.load(cache)
    else:
        encoder = Model(root / "sentence-transformers", 256)
        vectors = encoder.predict([d["content"] for d in docs], embed=True)
        cosine = encoder.predict(list(questions.values()), embed=True) @ vectors.T
        np.save(cache, cosine)
    print("Embedded", flush=True)
    bm = BM25Engine()
    bm.index_chunks(docs)
    reranker = Model(root / "cross-encoder", 512)
    runs = {}
    timings = []
    for i, (qid, text) in enumerate(questions.items()):
        start = time.perf_counter()
        sparse = bm.search(text, 20)
        dense = [docs[j] for j in np.argsort(-cosine[i], kind="stable")[:20]]
        hybrid = fuse_rrf(dense, sparse)[:20]
        cache = root / args.dataset / ("rerank-" + qid + ".json")
        ids = [c["chunk_id"] for c in hybrid]
        cached = json.loads(cache.read_text()) if args.reuse and cache.exists() else {}
        if cached.get("ids") == ids:
            logits = cached["scores"]
        else:
            logits = reranker.predict([(text, c["content"]) for c in hybrid]).flatten().tolist()
            cache.write_text(json.dumps({"ids": ids, "scores": logits}))
        reranked = sorted([dict(c, rerank_score=z) for c,z in zip(hybrid, logits)],
                          key=lambda c: -c["rerank_score"])
        for name, hits in (("bm25", fuse_rrf([], sparse, 0)), ("dense", fuse_rrf(dense, [], 1)),
                           ("hybrid", hybrid), ("hybrid_reranked", reranked)):
            for label, ranked in ((name, hits), (name+"_mmr", apply_mmr(hits, top_n=10, mmr_lambda=0.5))):
                runs.setdefault(label, {})[qid] = {d["chunk_id"]:float(10-r) for r,d in enumerate(ranked[:10])}
        timings.append(time.perf_counter()-start)
        if i % 50 == 0:
            print(i, round(sum(timings), 2), flush=True)
    report = {"dataset":args.dataset, "split":"test", "documents":len(docs), "queries":len(questions),
              "metrics":{name:score(qrels, run) for name,run in runs.items()}}
    print(json.dumps(report, indent=2))
    (root / (args.dataset+"-report.json")).write_text(json.dumps(report, indent=2)+"\n")
    (root / (args.dataset+"-runs.json")).write_text(json.dumps(runs))


if __name__ == "__main__":
    main()
