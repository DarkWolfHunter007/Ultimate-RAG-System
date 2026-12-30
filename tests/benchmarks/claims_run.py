"""Single-fact QA with a local test provider and RAGChecker's metric code.

The scorer consumes reviewed labels. No LLM judge or automatic entailment is implied.
"""
import asyncio
import importlib
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core.adaptive_engine import AdaptiveEngine
from retrieval.bm25_engine import BM25Engine


class LocalQA:
    def __init__(self, folder):
        self.tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.encoder, self.decoder = [
            ort.InferenceSession(str(folder/(part+"_model_quantized.onnx")), options,
                                 providers=["CPUExecutionProvider"]) for part in ("encoder","decoder")]

    async def generate_completion(self, prompt, **kwargs):
        # Adapt the batch user prompt to the small T5 question-answering format.
        context, question = prompt.removeprefix("Context Documents:\n").split("\n\nUser Question: ")
        passages = [part.split("\n",1)[1] for part in context.split("\n\n---\n\n")]
        prompt = "Read this and answer the question. " + " ".join(passages) + "\nQuestion: " + question
        ids = np.array([self.tokenizer.encode(prompt).ids], dtype=np.int64)
        mask = np.ones_like(ids)
        state = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        generated = [0]
        for _ in range(32):
            output = self.decoder.run(None, {"encoder_hidden_states":state, "encoder_attention_mask":mask,
                                             "input_ids":np.array([generated], dtype=np.int64)})[0]
            token = int(output[0,-1].argmax())
            if token == 1:
                break
            generated.append(token)
        return {"content": self.tokenizer.decode(generated)}


async def generate(models):
    fixture = json.loads((HERE.parent/"sample.json").read_text())
    docs = [{"chunk_id":str(i), "content":text, "metadata":{"source":"sample.pdf", "page":i}}
            for i,text in enumerate(fixture["pages"],1)]
    bm = BM25Engine()
    bm.index_chunks(docs)

    class Index:
        def count(self):
            return len(docs)

        def get_by_ids(self, ids):
            return {}

    with tempfile.TemporaryDirectory() as tmp, patch("core.config_manager.CONFIG_FILE_PATH", tmp+"/settings.json"):
        engine = AdaptiveEngine(Index(), bm)
        engine.model_router = LocalQA(models)
        engine.config_mgr.update_config({"hybrid_alpha":0, "top_n_final":3, "strict_evidence":False,
                                         "llm_model":"Xenova/flan-t5-small"})
        rows = []
        for i,case in enumerate(fixture["cases"]):
            result = await engine.execute_rag_pipeline(case["query"])
            rows.append({"id":i, "query":case["query"], "expected_page":case["page"],
                         "pages":[c["metadata"]["page"] for c in result["contexts"]],
                         "answer":result["answer"]})
        return rows


def score(rows, checkout, reviews=None):
    # Load just the upstream pure metric modules. The package root imports hosted judge clients.
    package = ModuleType("ragchecker")
    package.__path__ = [str(checkout/"ragchecker")]
    sys.modules["ragchecker"] = package
    computation = importlib.import_module("ragchecker.computation")
    if reviews is None:
        reviews = json.loads((HERE/"reviewed-claims.json").read_text())
    if len(rows) != len(reviews):
        raise ValueError("Review coverage mismatch")
    values = []
    for row, reviewed in zip(rows, reviews):
        if any(row[k] != reviewed[k] for k in ("id","query","answer","pages","expected_page")):
            raise ValueError("Output changed. Review the new claims before scoring.")
        def label(ok):
            return "Entailment" if ok else "Neutral"
        result = computation.RAGResult(query_id=str(row["id"]), query=row["query"],
            gt_answer=reviewed["reference"], response=row["answer"],
            answer2response=[label(x) for x in reviewed["correct_claims"]],
            response2answer=[label(reviewed["complete"])],
            retrieved2answer=[[label(p==row["expected_page"]) for p in row["pages"]]],
            retrieved2response=[[label(p in support) for p in row["pages"]]
                                for support in reviewed["support_pages"]])
        computation.evaluate_retrieval(result)
        computation.evaluate_f1(result)
        computation.evaluate_faithfulness(result)
        values.append(result.metrics)
    return {metric: round(float(np.mean([row[metric] for row in values])),5) for metric in values[0]}


if __name__ == "__main__":
    rows = asyncio.run(generate(Path(sys.argv[1])))
    if len(sys.argv) == 2:
        print(json.dumps(rows, indent=2))
    else:
        print(json.dumps(score(rows, Path(sys.argv[2])), indent=2))
