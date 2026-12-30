"""Evaluate top-one hybrid retrieval and FLAN on the fixed single-fact development set.

Usage: python tests/benchmarks/qa_semantic.py BGE_DIR FLAN_DIR [RAGCHECKER_DIR]
BGE_DIR contains tokenizer.json and the quantized ONNX file as model.onnx.
Run without the third path to inspect predictions before assigning claim labels.
"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from claims_run import AdaptiveEngine, BM25Engine, HERE, LocalQA


class BGE:
    def __init__(self, folder):
        self.tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=512)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder / 'model.onnx'), opts,
                                             providers=['CPUExecutionProvider'])

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        arrays = {key: np.asarray([getattr(t, attr) for t in batch], dtype=np.int64)
                  for key, attr in [('input_ids', 'ids'), ('attention_mask', 'attention_mask'),
                                    ('token_type_ids', 'type_ids')]}
        inputs = {i.name: arrays[i.name] for i in self.session.get_inputs()}
        cls = self.session.run(None, inputs)[0][:, 0, :]
        return cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)

    async def generate_embeddings(self, texts):
        return self.encode(['Represent this sentence for searching relevant passages: ' + t
                            for t in texts]).tolist()


async def generate(bge, flan):
    fixture = json.loads((HERE.parent / 'sample.json').read_text())
    pages = fixture['pages']
    docs = [dict(chunk_id=str(i), content=text, metadata=dict(page=i, source='sample.pdf'))
            for i, text in enumerate(pages, 1)]
    bm = BM25Engine()
    bm.index_chunks(docs)
    encoder = BGE(bge)
    vectors = encoder.encode(pages)

    class Index:
        def count(self):
            return len(docs)

        def get_by_ids(self, ids):
            return {}

        def search_vector(self, query_text, top_k, query_embedding):
            scores = vectors @ np.asarray(query_embedding)
            return [docs[i] for i in np.argsort(-scores, kind='stable')[:top_k]]

    with tempfile.TemporaryDirectory() as tmp, patch('core.config_manager.CONFIG_FILE_PATH',
            tmp+'/settings.json'), patch('core.adaptive_engine.expand_query', AsyncMock(return_value=[])):
        engine = AdaptiveEngine(Index(), bm)
        engine.model_router = LocalQA(flan)
        engine.model_router.generate_embeddings = encoder.generate_embeddings
        engine.config_mgr.update_config(dict(hybrid_alpha=0.65, top_n_final=1, strict_evidence=False,
                                             embedding_model='bge-small-en-v1.5', llm_model='flan-t5-small'))
        rows = []
        for i, case in enumerate(fixture['cases']):
            result = await engine.execute_rag_pipeline(case['query'])
            rows.append(dict(id=i, query=case['query'], expected_page=case['page'],
                             pages=[c['metadata']['page'] for c in result['contexts']],
                             answer=result['answer']))
        return rows


def quote_fallback(row, pages):
    """For short, single-source extractive QA only. No references used."""
    if len(row['pages']) != 1:
        return row
    source = pages[row['pages'][0] - 1].strip()
    answer = row['answer'].strip()
    if source and len(source) <= 200 and answer and answer.casefold() not in source.casefold():
        return dict(row, answer=source)
    return row


def evaluate(rows, checkout):
    from claims_run import score

    pages = json.loads((HERE.parent / 'sample.json').read_text())['pages']
    reviews = json.loads((HERE / 'qa_reviewed.json').read_text())
    guarded = [quote_fallback(row, pages) for row in rows]
    labels = [dict(review, **review.get('fallback', {})) for review in reviews]
    return {
        'scope': '16 development questions, manual claim labels, RAGChecker metrics. '
                 'Quote fallback designed after observing raw outputs.',
        'raw': score(rows, checkout, reviews),
        'with_quote_fallback': score(guarded, checkout, labels),
        'fallback_count': sum(a != b for a, b in zip(rows, guarded)),
    }


if __name__ == '__main__':
    predictions = asyncio.run(generate(Path(sys.argv[1]), Path(sys.argv[2])))
    report = predictions if len(sys.argv) == 3 else evaluate(predictions, Path(sys.argv[3]))
    print(json.dumps(report, indent=2))
