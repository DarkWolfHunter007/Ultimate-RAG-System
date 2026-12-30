# Historical release notes

These entries describe earlier implementation stages. Use the current README and test guide for supported behavior.

## 🏷️ Release Notes

### **v1.4.0 — Async SSE Token Streaming**
- 🌊 **Word-by-Word Token Streaming**: Added `/api/query/stream` SSE endpoint delivering real-time tokens as they are generated, powered by `execute_rag_stream()` in `AdaptiveEngine`.
- ⚡ **`execute_rag_stream()`**: Extracts shared `_prepare_rag_context()` helper to eliminate code duplication between batch and streaming pipelines.
- 🔌 **`stream_completion()` in ModelRouter**: Async generator method streaming raw token chunks from OpenRouter and Ollama providers.
- ✅ Zero breaking change to the existing `/api/query` batch endpoint.

### **v1.3.0 — Document Structure & PDF Layout Preservation**
- 📄 **Newline PDF Line Joining**: Changed PDF line assembly from space-join to newline-join, preserving bullet lists, Markdown tables, and paragraph breaks in parsed output.
- 🧩 **List Block Preservation**: Semantic chunker now treats bulleted/dashed list blocks as unbreakable units — no mid-list sentence splits.
- 🔤 **Upgraded Sentence Splitter Regex**: Avoids splitting on decimal numbers (e.g. `3.14`), section titles, and known abbreviations (`Mr.`, `Dr.`, `vs.`).

### **v1.2.0 — Dev Test Suite Isolation**
- 🧪 **Eval Harness Relocated**: `eval_harness.py` moved from `analytics/` → `tests/` to fully isolate the testing suite from the production runtime — zero core dependencies on `tests/`.
- 🤖 **Synthetic Dataset Generator**: Added `tests/dataset_generator.py` — uses `ModelRouter` to auto-generate ground-truth Q&A pairs per chunk (Prajwal BM method).
- ✅ **Unittest Suite**: Added `tests/test_pipeline.py` — stdlib `unittest` coverage for parse → chunk → BM25 → RRF pipeline.
- 🔧 **sys.path Bootstrapping**: All test scripts self-resolve the project root, so they can be invoked directly from inside `tests/`.

### **v1.1.0 — Chunking & Semantic Search Upgrade**
- 🏗️ **Structural Boundary Splitting**: Chunks now split on Markdown headings (`#`/`##`/`###`), fenced code blocks, and table rows to preserve document structure.
- 🔗 **Sliding Window Overlap**: Carries 2 trailing sentences across chunk boundaries for retrieval context continuity.
- 🏷️ **Breadcrumb Context Prepending**: Every child chunk is prefixed with `[Context: Heading Path]` for grounded retrieval.
- 🎯 **Vector Similarity Thresholding**: Filters out low-confidence vector results below `0.15` cosine similarity before RRF fusion.
- 📐 **N-gram MMR + RRF Score Boosting**: MMR diversity now uses subword character 3-gram + word token overlap; RRF fusion additionally boosts by raw vector similarity score.

### **v1.0.1 (Patch Release)**
- 🎨 **ChatGPT-Style UI Layout**: Complete interface architectural overhaul featuring locked `100vh` viewport, fixed left sidebar with independent scrolling for 100+ chats, and floating smooth scroll-to-bottom arrow.
- 📄 **Native Word (`.docx`) Support**: Integrated Microsoft Word document parsing with zero-dependency stdlib fallback (`zipfile` + `xml.etree`).
- 🔀 **Multi-Query Expansion & RAG-Fusion**: Automatic query rephrasing into 3 perspectives combined using Reciprocal Rank Fusion (RRF).
- 🔁 **Self-RAG Corrective Refinement**: Automated self-evaluation loop that detects missing evidence and refines generated answers.
- 📊 **Embedded Telemetry Metadata**: Active model, provider, and hybrid mode metadata directly rendered inside the RAG Telemetry drawer on every answer.

### **v1.0.0 — Ponytail Architecture Sweep**
- 🧹 **Dead Code Removal**: Deleted zero-caller aliases, no-op wrappers, and speculative abstractions across all core modules.
- 🐍 **Native Typing Modernisation**: Replaced `Dict`, `List`, `Tuple` typing imports with Python 3.9+ built-in `dict[]`, `list[]` generics throughout the codebase.
- 🔧 **Helper Extraction**: Extracted `_openrouter_headers()` in `ModelRouter` and `_emit_child`/`_emit_parent` closures in `SemanticChunker` to eliminate duplicated dict construction.
- ⚙️ **FastAPI Lifespan Migration**: Replaced deprecated `@app.on_event('startup')` with the modern `asynccontextmanager` lifespan handler.

---

## 📜 License & Credit

Created and maintained by **Allen MT Maliyil** ([@DarkWolfHunter007](https://github.com/DarkWolfHunter007)). Distributed under the MIT License.
