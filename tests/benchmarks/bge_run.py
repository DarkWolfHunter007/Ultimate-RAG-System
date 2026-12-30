"""Independent document retrieval experiment using BGE-small and existing SciFact labels."""
import json
import sys
from pathlib import Path
import numpy as np
from beir_run import load, score, BM25Engine, fuse_rrf
from models import Model


def run(root):
    docs, queries, qrels = load(root / "scifact")
    model = Model(root, 256, filename="model.onnx")
    def encode(texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = model.predict([texts[i] for i in order], embed=True, cls=True)
        return vectors[np.argsort(order)]
    corpus = encode([d["content"] for d in docs])
    q = encode(["Represent this sentence for searching relevant passages: " + s for s in queries.values()])
    similarities = q @ corpus.T
    bm = BM25Engine()
    bm.index_chunks(docs)
    runs = {"dense":{}, "hybrid":{}, "weighted":{}}
    for i,(qid,text) in enumerate(queries.items()):
        dense = [docs[j] for j in np.argsort(-similarities[i], kind="stable")[:20]]
        sparse = bm.search(text,20)
        for name, hits in (("dense", dense), ("hybrid",fuse_rrf(dense,sparse)),
                           ("weighted",fuse_rrf(dense,sparse,alpha=.65,k=10))):
            runs[name][qid] = {h["chunk_id"]:10.0-rank for rank,h in enumerate(hits[:10])}
    return {name:score(qrels,results) for name,results in runs.items()}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
