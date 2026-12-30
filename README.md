# Ultimate RAG System v1.5.0

[Release notes](CHANGELOG.md) · [Upgrade and rollback](#upgrade-and-rollback) · [Diagnostics](#diagnostics)

Built by [Allen MT Maliyil](https://github.com/DarkWolfHunter007).

Upload documents, retrieve relevant passages and ask questions with OpenRouter or Ollama.
The app stores documents, vectors, configuration and chat history under `data/`.
Run it from the project root as a single local user. There is no login or tenant isolation.

## Upgrade and rollback

1. Stop the running server. Copy the entire `data/` directory to a private backup outside the checkout. It contains credentials, conversations, uploaded documents and Chroma storage.
2. Install v1.5.0 in a fresh directory and virtual environment. Copy the backed-up data into the new project root. Never point two running servers at the same database.
3. Run `python main.py --version`, then start the server. Verify a saved chat, a keyword lookup and a known source page. Keep the original embedding model for an existing index.
4. If startup reports unreadable settings or chats, restore the affected JSON file from backup. To roll back, stop the new server and restart the previous version with an untouched copy of the original data.

## Choose the build

| Purpose | Command from the project root | What you get |
| --- | --- | --- |
| Standard runtime | `python main.py` | Workspace, settings, upload, chat and source excerpts |
| Test build from a dev checkout | `python tests/dev_server.py` | The same workspace plus a source inspector at `/diagnostics` and a retrieval-only API |
| Offline sample from a dev checkout | `python tests/eval_harness.py` | A generated PDF and a repeatable BM25 retrieval check |

Run one server at a time. Both use port 8000 and share data when launched from the same directory.
For experiments, use a separate checkout. See the [test guide on dev](https://github.com/DarkWolfHunter007/Ultimate-RAG-System/blob/dev/tests/README.md) for results, reproduction and release checks.

## Start locally

Use Python 3.10 or newer. The test environment used Python 3.12.
From the extracted runtime archive or a repository checkout, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Open [the workspace](http://127.0.0.1:8000). The server binds to loopback by default.
Keep it private. Use `--debug` only during development because detailed logs may contain document text.

1. In Settings, choose a chat model and an embedding model. Each registered embedding model uses its own provider. Choosing Ollama for chat alone can still send documents to a cloud embedding service.
2. Configure the required providers. For OpenRouter, set `OPENROUTER_API_KEY` before launch or enter a key in Settings. A key saved through the UI is stored in local JSON. API responses indicate whether a key exists and omit the value. For Ollama, install the selected models and check the base URL, normally `http://localhost:11434`.
3. Ping both models, upload a short known document and check the file status. Uploads require a working embedding model even when keyword search is selected.
4. Ask a question with a known answer. Open **Retrieved Document Excerpts** to verify the file, page and text given to the model. Check the execution breakdown for fallbacks.

### Ingestion and storage

The parser accepts PDF, PNG, JPEG, DOCX, Markdown and UTF-8 text. Convert legacy .doc files to DOCX.
Chroma persists the vectors. The app rebuilds the in-memory BM25 index from searchable chunks at startup.
Changing the embedding model while the index contains data returns HTTP 409, even if the vector dimensions match.

Existing documents are not reprocessed automatically. To compare OCR
results without removing a previous upload, use a new filename. A duplicate
name is rejected. If embedding dimensions change, switch back to the
original model or back up source files before clearing and rebuilding.
Clearing the corpus also deletes uploaded files.

### OCR for scanned pages and images

The app calls [SoMarkAI/OXR-1.0](https://huggingface.co/SoMarkAI/OXR-1.0)
for PNG/JPEG uploads and PDF pages with images or drawings but no native
text. A page with selectable text (even just a page number) uses native
extraction. Blank pages are skipped. OCR runs page by page, retaining PDF
page numbers. An unavailable service fails the file before indexing.

Run the official OXR service on a Linux NVIDIA BF16 GPU host (24 GB VRAM
minimum for low concurrency, CUDA 13 compatible driver, NVIDIA Container
Toolkit, Docker and Hugging Face CLI). These commands use port 8001 to
keep port 8000 available for the RAG server.

```bash
git clone https://github.com/SoMarkAI/OXR.git
cd OXR
hf download SoMarkAI/OXR-1.0 --local-dir ./models/OXR-1.0
docker build -f docker/Dockerfile.allinone -t oxr-1.0 .
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8001:8000 \
  -v "$PWD/models/OXR-1.0:/models/oxr-model:ro" oxr-1.0
```

The default is `OXR_BASE_URL=http://127.0.0.1:8001/v1`. For a different
trusted service, set this variable before starting the RAG app. Include
the version prefix and omit `/parse/sync`. The optional `OXR_API_KEY`
defaults to `dummy`. The endpoint receives rendered page images. Keep it
private. No public API fallback is enabled. By default the OCR client ignores environment proxies.
On a trusted network that requires proxy routing or a custom CA bundle, set
`OXR_TRUST_ENV=1` before starting the app. This lets HTTPX read the environment's
proxy and certificate settings. Install `httpx[socks]` separately if you use SOCKS.

## Retrieval and answers

- Hybrid alpha 0 uses BM25 alone. Alpha 1 requires dense retrieval. Values between them combine ranked lists with weighted reciprocal rank fusion. If vectors are unavailable in hybrid mode, check the telemetry for a BM25 fallback.
- Dense and hybrid modes can use the chat provider to expand the question or generate a hypothetical passage. Query expansion, embeddings and answer calls may incur provider charges.
- Top K limits candidates. Top N limits distinct parent passages after ranking and diversity selection. A small index follows the same ranking path. This is a passage search, so a broad summary can omit material.
- The optional neural reranker requires a separately installed `sentence-transformers` package and model weights. The execution breakdown reports when it falls back.
- The chat UI calls `POST /api/query`. API clients can use `POST /api/query/stream` with the same JSON body, for example `{"query":"Which cabinet holds AX71?"}`. A successful stream emits header, token and result events followed by `[DONE]`. Handle error events before treating a stream as successful. Evidence review buffers the answer for a possible retry.
- The three overlap percentages describe shared vocabulary. They cannot establish factual accuracy, recall against labeled evidence or whether a claim is supported. Evidence review retries once below 70% answer-word overlap. Verify important claims against the displayed sources.

## Diagnostics

Open the execution breakdown beneath an answer to inspect the request ID, actual stage times, retrieval fallbacks and errors. Local timing works without a tracing account. The [development guide](https://github.com/DarkWolfHunter007/Ultimate-RAG-System/blob/dev/tests/README.md#benchmark-suite-and-trace-diagnostics) covers upload diagnostics, trace export and the [benchmark suite](https://github.com/DarkWolfHunter007/Ultimate-RAG-System/blob/dev/tests/benchmarks/README.md).

## What changed in v1.5.0

Settings now reach the router and retriever together. Upload failures preserve existing documents.
Rank fusion honors disabled channels and resets ranks for each query variation. Parent text is shown once and matches the evidence passed to the model.
Batch and streaming requests share answer preparation and save completed conversations.
The [test guide](https://github.com/DarkWolfHunter007/Ultimate-RAG-System/blob/dev/tests/README.md) records known limitations and describes how to build the runtime archive.


## Known limitations

Scans with a selectable footer can bypass OCR. Similar records can be confused during generation. Check identifiers, dates and numbers against the source passages.
On BEIR SciFact, equal-weight hybrid retrieval reached 0.69136 nDCG@10 and 84.27% Recall@10 before diversity selection. These figures cover document retrieval on that dataset. They do not predict answer accuracy on your own files.

## Development

Use a separate checkout of `dev` for diagnostics. Run `python -m unittest discover -s tests -v` and `node --check ui/static/app.js` before merging. Live OCR is opt-in. For a clean runtime ZIP, run `git archive --format=zip --output=../ultimate-rag-v1.5.0.zip HEAD` from the release commit. The repository retains test sources for contributors.
