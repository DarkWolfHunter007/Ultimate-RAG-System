# Release history

## v1.5.0 · 30 December 2026

### Retrieval and document handling

- Added SoMark OXR for scanned PDF pages and PNG or JPEG uploads. Native PDF text extraction remains available without an OCR service.
- Preserved Markdown headings, PDF page numbers and parent passages. Restored keyword search after restart.
- Fixed rank fusion, duplicate parent context and cross-encoder score handling during diversity selection.
- Protected the existing index against incompatible embeddings. Duplicate filenames are rejected and failed uploads are staged separately.

### Reliability and diagnostics

- Shared live model settings across the API, router and retrieval engine. Saved credentials stay out of settings responses.
- Added per-request timing, trace IDs and fallback reporting. Saved complete chat turns together. Unreadable chat or settings files stop startup with recovery guidance.
- Aligned the browser, API and CLI version. The standard runtime excludes benchmark data, test endpoints and evaluation dependencies.

### Upgrade notes

The default host is now 127.0.0.1. Existing files are not automatically reprocessed. Back up the entire data directory before updating. See the README for upgrade steps, rollback and current limitations.
