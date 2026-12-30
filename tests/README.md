# Test build and retrieval evaluation

## What we measured

On 30 December 2026 the offline sample retrieved the correct evidence first for **13 of 16 questions**. The other three questions returned no matching evidence in the first five results.

| Sample | Hit@1 | Hit@5 | MRR@5 | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| 12 synthetic text PDF pages, 16 questions, BM25 | 81.25% | 81.25% | 0.8125 | 0.8125 |

The [per-question sample report](sample-results.json) includes expected evidence, ranked excerpts and retrieval steps. Latencies describe one local run.

All successful hits were first, so all four metrics agree. The fixture tests PDF text extraction, chunking, keyword retrieval, rank fusion, diversity selection and parent lookup. It uses an in-memory lookup for parent text. It does not measure real embeddings, OCR, generated answers or a user's corpus.

| Missed query | Expected evidence | Why it failed |
| --- | --- | --- |
| Who endorsed the waterway assessment? | Page 11, Rina | The page says “canal survey report” and “signed”. |
| Name the person responsible for inspecting bearings on the southern crossing | Page 2, Omar | The page says “south bridge bearing inspection”. |
| Duration of shutdown for northern crossing | Page 3, nine days | The page says “north bridge deck closure”. |

An initial 12-question run scored 12/12. One match depended on the word “the”. We removed common English function words from keyword queries and added four cases. The original run should not be used as a baseline. Freeze the updated fixture for comparisons.

The historical 87.5% figure used a different evaluation. It concatenated vector and keyword lists, allowed any single keyword match and bypassed the application's final ranking. The legacy keyword examples in `data/eval_dataset.json` are excluded from scoring.

## Reproduce from source

```bash
git clone --branch dev https://github.com/DarkWolfHunter007/Ultimate-RAG-System.git
cd Ultimate-RAG-System
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/eval_harness.py --report data/sample-results.json
```

The offline sample needs no provider key or GPU. The integration tests use temporary Chroma storage and simulated provider responses. Live OCR is skipped unless you start the [OXR service](../README.md#ocr-for-scanned-pages-and-images) and run

```bash
OXR_LIVE_TEST=1 python -m unittest discover -s tests -p test_ocr.py -k live
```

This smoke test checks one known word. For an OCR quality study, manually transcribe held-out scans and compare text, tables, reading order and page references separately.

## Check your own documents

1. Run `python tests/dev_server.py` in a separate checkout. Upload the evaluation documents at [the workspace](http://127.0.0.1:8000). Use [Check sources](http://127.0.0.1:8000/diagnostics) to inspect the exact context, page number, matching child excerpt and best ranks. The test server adds `POST /api/retrieve` with a JSON body such as `{"query":"Which cabinet holds AX71?"}`. It skips answer generation. Hybrid and dense modes can still call paid providers.
2. Create `data/reviewed.json` as a JSON array. For each question, record one correct filename, one 1-based page and a short distinctive quote copied from the source. Use real user wording. Include exact IDs, similar names, paraphrases, tables and scans. Keep a held-out set separate from tuning cases.

```json
[
  {"query":"Which cabinet holds AX71?", "source":"inspection.pdf", "page":10, "evidence":"cabinet D9"}
]
```

3. In a second terminal at the project root, run the command below. Set the final context limit to at least K. Start with alpha 0, then repeat at 0.5 and 1 with different report names. Hold documents, labels, model versions and other settings fixed. Inspect the recorded steps for fallbacks before comparing modes.

```bash
python tests/eval_harness.py --cases data/reviewed.json -k 5 --report data/keyword.json
```

4. Review each miss in the report. If text is missing from extraction, fix parsing or OCR first. If the evidence is present but ranks poorly, compare keyword and vector ranks. If it is already in the selected context, inspect the answer separately. Reports contain source excerpts. Keep them private.

A hit requires the exact source and page plus the quote, ignoring case and whitespace. Hit@K measures the share of questions with a hit by K. MRR averages reciprocal first-hit ranks, counting misses as zero. nDCG uses one binary relevance target per question with logarithmic rank discount. This scorer cannot evaluate multiple required passages or alternative correct sources. Quote matching can penalize equivalent text with different punctuation.

For answer evaluation, use the chat endpoint with a separate reviewed set of answerable and unanswerable questions. Record factual correctness, evidence support and correct refusals independently. A retriever can return plausible but irrelevant text. A high overlap score or a successful HTTP request cannot establish answer quality.

## Release checks

The test server mounts the normal app. The standard server exposes neither diagnostic route. The repository stores tests alongside the code. Git export rules omit tests, sample data and design notes from the runtime archive. Opik is optional and absent from runtime requirements. A full source checkout still contains the tests.

```bash
git archive --format=zip --output=../ultimate-rag-runtime.zip HEAD
python -m zipfile -l ../ultimate-rag-runtime.zip
```

Verify the archive contains no `data/` or `tests/`. Start it from a clean directory using `python main.py`. Check that the workspace loads and both `/diagnostics` and `/api/retrieve` return 404. Keep changes on dev until the owner approves merging to main. The sample alone does not justify release.

## External benchmarks

- [TREC RAG](https://trec-rag.github.io/) provides a shared evaluation for retrieval and generation.
- [BEIR](https://github.com/beir-cellar/beir) evaluates retrieval across datasets.
- [OmniDocBench](https://github.com/opendatalab/OmniDocBench) focuses on document parsing.

These are external reference points. The sample is a local regression check and has no official benchmark status.

## Benchmark suite and trace diagnostics

The [external benchmark guide](benchmarks/README.md) documents the separate test dependencies, datasets, model adapters, evaluation scope and results. The keyword sample above remains a quick smoke test.

Open the execution breakdown below a chat reply to see its trace ID, stage durations in milliseconds, and any fallbacks. A failed provider call returns a trace in the HTTP error or streaming error event. Failed answers are not saved in chat history. The live drawer shows their diagnostics until the conversation is reloaded. A successful chat stores its final trace with the answer. A streaming header is an earlier snapshot.

The dev-only source inspector shows the latest upload batch, page and OCR counts, embedding and indexing timings, and per-question retrieval stages. Use **Download trace** for a JSON copy of the current retrieval trace. An upload trace covers one file through index commit and excludes the batch BM25 rebuild. Upload status is in memory and resets on restart.

| Symptom | Inspect first |
| --- | --- |
| No evidence returned | Index lookup, parsed page count, empty index and selected parents |
| Hybrid appears to be keyword only | Failed query embeddings, vector hits and BM25 fallback |
| Ranking changes unexpectedly | Query variants, fusion candidate count, cross-encoder availability and MMR selection |
| The answer arrives slowly | Query expansion, embeddings, reranking, synthesis and evidence review durations |
| An upstream provider fails | Error stage, exception type, configured provider and model |

Local traces work without Opik. They exclude document text, query text, API keys and raw exception messages. Model names and timing data remain visible. Configured third-party tracing is separate and may collect payloads. Keep private diagnostics local.
