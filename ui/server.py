import os
import shutil
import tempfile
import time
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import Any, Optional

import httpx
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from analytics.telemetry_logger import TelemetryLogger
from uuid import uuid4
from pydantic import BaseModel, ValidationError

from core.config_manager import SystemConfig, CustomModel
from core.chat_manager import ChatManager
from core.version import VERSION
from core.adaptive_engine import AdaptiveEngine
from ingestion.multi_parser import parse_file
from ingestion.semantic_chunker import SemanticChunker
from ingestion.vector_indexer import VectorIndexer
from retrieval.bm25_engine import BM25Engine

logger = logging.getLogger(__name__)

# Initialize Core Services
vector_indexer = VectorIndexer()
bm25_engine = BM25Engine()
adaptive_engine = AdaptiveEngine(vector_indexer, bm25_engine)
config_mgr = adaptive_engine.config_mgr
chat_mgr = ChatManager()


async def detect_and_store_embedding_dimension() -> Optional[int]:
    """Pings active embedding model to determine vector dimension and persists to system_config.json."""
    try:
        cfg = config_mgr.get_config()
        if cfg.embedding_model:
            embs = await adaptive_engine.model_router.generate_embeddings(["ping"])
            if embs and len(embs) > 0 and len(embs[0]) > 0:
                dim = len(embs[0])
                current = config_mgr.get_config()
                if (cfg.embedding_provider, cfg.embedding_model) != (current.embedding_provider, current.embedding_model):
                    return None
                config_mgr.update_config({"embedding_dimension": dim})
                logger.info(f"⚡ Active embedding model '{cfg.embedding_model}' dimension detected ({dim}d). Saved to system_config.json.")
                return dim
    except Exception as e:
        logger.info(f"Embedding dimension detection note: {e}")
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    bm25_engine.index_chunks(vector_indexer.get_all_chunks())
    await detect_and_store_embedding_dimension()
    yield


app = FastAPI(title="Ultimate-RAG-System API", version=VERSION, lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str
    chat_id: Optional[str] = None


class AddModelRequest(BaseModel):
    id: str
    name: str
    provider: str = "openrouter"
    type: str = "llm"


class PingModelRequest(BaseModel):
    provider: str = "openrouter"
    model: str
    type: Optional[str] = "llm"
    openrouter_api_key: Optional[str] = None
    ollama_base_url: Optional[str] = None


class ResetConfigRequest(BaseModel):
    clear_credentials: bool = False
    clear_custom_models: bool = False


@app.get("/api/config")
async def get_config():
    return config_mgr.get_config().public()


@app.post("/api/config")
async def update_config(req: dict[str, Any]):
    cfg = config_mgr.get_config()
    if any(k not in SystemConfig.model_fields or k in {"custom_models", "openrouter_base_url", "embedding_dimension"} for k in req):
        raise HTTPException(422, "Unknown or read-only setting.")
    try:
        candidate = SystemConfig(**{**cfg.model_dump(), **req})
    except ValidationError:
        raise HTTPException(422, "Invalid settings.")
    for model in candidate.custom_models:
        if model.id == candidate.llm_model and (model.provider != candidate.provider or model.type != "llm"):
            raise HTTPException(422, "Select a chat model for the chosen provider.")
        if model.id == candidate.embedding_model and model.type != "embedding":
            raise HTTPException(422, "Select an embedding model.")
    changed = (candidate.embedding_model, candidate.embedding_provider) != (cfg.embedding_model, cfg.embedding_provider)
    if _upload_lock.locked():
        raise HTTPException(409, "Wait for the upload to finish before changing settings.")
    if changed and vector_indexer.count():
        raise HTTPException(409, "Changing embedding models requires a new index. Back up documents before rebuilding.")
    if changed:
        candidate.embedding_dimension = None
    updated = config_mgr.update_config(candidate.model_dump())
    if changed:
        asyncio.create_task(detect_and_store_embedding_dimension())
    return updated.public()


@app.post("/api/config/reset")
async def reset_config(req: ResetConfigRequest):
    if _upload_lock.locked():
        raise HTTPException(409, "Wait for the upload to finish.")
    updated = config_mgr.reset_config(req.clear_credentials, req.clear_custom_models, bool(vector_indexer.count()))
    return updated.public()


@app.post("/api/models")
async def add_custom_model(req: AddModelRequest):
    if not req.id.strip() or not req.name.strip() or req.provider not in {"ollama","openrouter"} or req.type not in {"embedding","llm"}:
        raise HTTPException(422, "Invalid model registration.")
    model = CustomModel(id=req.id.strip(), name=req.name.strip(), provider=req.provider, type=req.type)
    if any(m.id == model.id for m in config_mgr.get_config().custom_models):
        raise HTTPException(409, "That model ID is already registered.")
    updated = config_mgr.add_model(model)
    return updated.public()


@app.delete("/api/models/{model_id:path}")
async def remove_custom_model(model_id: str):
    cfg = config_mgr.get_config()
    if model_id in {cfg.llm_model, cfg.embedding_model}:
        raise HTTPException(409, "Select a different model before removing this one.")
    updated = config_mgr.remove_model(model_id)
    return updated.public()


@app.post("/api/models/ping")
async def ping_model(req: PingModelRequest):
    start_time = time.time()
    cfg = config_mgr.get_config()
    provider = req.provider or cfg.provider
    key = req.openrouter_api_key or cfg.openrouter_api_key
    ollama_url = req.ollama_base_url or cfg.ollama_base_url

    is_embedding = (req.type == "embedding") or ("embed" in req.model.lower())

    if provider == "openrouter":
        if not key.strip():
            return {
                "status": "error",
                "latency_ms": 0,
                "message": "Missing OpenRouter API Key. Please configure your API key first."
            }

        headers = {
            "Authorization": f"Bearer {key.strip()}",
            "HTTP-Referer": "https://github.com/Ultimate-RAG-System",
            "X-Title": "Ultimate RAG System",
            "Content-Type": "application/json"
        }

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                if is_embedding:
                    endpoint = f"{cfg.openrouter_base_url}/embeddings"
                    payload = {"model": req.model, "input": ["ping"]}
                else:
                    endpoint = f"{cfg.openrouter_base_url}/chat/completions"
                    payload = {
                        "model": req.model,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1
                    }

                resp = await client.post(endpoint, headers=headers, json=payload)
                elapsed_ms = round((time.time() - start_time) * 1000)

                if resp.status_code == 200:
                    data = resp.json()
                    dimension = None
                    if is_embedding:
                        emb = data.get("data", [{}])[0].get("embedding", [])
                        dimension = len(emb) if isinstance(emb, list) else None
                        if not dimension:
                            return {"status": "error", "message": "No embedding returned.", "latency_ms": elapsed_ms}
                        if req.model == config_mgr.get_config().embedding_model and provider == cfg.embedding_provider:
                            config_mgr.update_config({"embedding_dimension": dimension})

                    msg = f"Success ({elapsed_ms}ms)! Embedding model '{req.model}' is valid (Dimension: {dimension}d)." if is_embedding and dimension else f"Success ({elapsed_ms}ms)! Model '{req.model}' is valid and responding."

                    return {"status": "ok", "latency_ms": elapsed_ms, "dimension": dimension, "message": msg}
                elif resp.status_code == 401:
                    return {"status": "error", "latency_ms": elapsed_ms, "message": "Unauthorized (401): Invalid OpenRouter API Key."}
                elif resp.status_code == 404:
                    return {"status": "error", "latency_ms": elapsed_ms, "message": f"Not Found (404): Model '{req.model}' was not found on OpenRouter."}
                else:
                    err_msg = resp.json().get("error", {}).get("message", resp.text[:120])
                    return {"status": "error", "latency_ms": elapsed_ms, "message": f"Error [{resp.status_code}]: {err_msg}"}
        except Exception as e:
            elapsed_ms = round((time.time() - start_time) * 1000)
            return {"status": "error", "latency_ms": elapsed_ms, "message": f"Connection Error: {str(e)[:150]}"}

    elif provider == "ollama":
        if is_embedding:
            target_url = f"{ollama_url.rstrip('/')}/api/embeddings"
            model_short = req.model
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(target_url, json={"model": model_short, "prompt": "ping"})
                    elapsed_ms = round((time.time() - start_time) * 1000)
                    if resp.status_code == 200:
                        emb = resp.json().get("embedding", [])
                        dimension = len(emb) if isinstance(emb, list) else None
                        if not dimension:
                            return {"status": "error", "message": "No embedding returned.", "latency_ms": elapsed_ms}
                        if req.model == config_mgr.get_config().embedding_model and provider == cfg.embedding_provider:
                            config_mgr.update_config({"embedding_dimension": dimension})
                        return {
                            "status": "ok",
                            "latency_ms": elapsed_ms,
                            "dimension": dimension,
                            "message": f"Success ({elapsed_ms}ms)! Ollama embedding '{model_short}' active (Dimension: {dimension}d)."
                        }
                    else:
                        return {"status": "error", "latency_ms": elapsed_ms, "message": f"Ollama Error [{resp.status_code}]: {resp.text[:120]}"}
            except Exception as e:
                elapsed_ms = round((time.time() - start_time) * 1000)
                return {"status": "error", "latency_ms": elapsed_ms, "message": f"Ollama Connection Failed ({ollama_url}): Ensure model '{model_short}' is installed."}
        else:
            target_url = f"{ollama_url.rstrip('/')}/api/tags"
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(target_url)
                    elapsed_ms = round((time.time() - start_time) * 1000)
                    if resp.status_code == 200:
                        models_data = resp.json().get("models", [])
                        model_names = [m.get("name", "") for m in models_data]
                        model_short = req.model
                        found = any(name in {model_short, model_short + ":latest"} for name in model_names)
                        if found:
                            return {
                                "status": "ok",
                                "latency_ms": elapsed_ms,
                                "message": f"Success ({elapsed_ms}ms)! Ollama host reachable." + (f" Model '{model_short}' is installed." if found else " Server online.")
                            }
                        else:
                            return {"status": "warning", "latency_ms": elapsed_ms, "message": f"Ollama reachable, but model '{model_short}' was not found in `ollama list`."}
                    else:
                        return {"status": "error", "latency_ms": elapsed_ms, "message": f"Ollama Error [{resp.status_code}]: {resp.text[:120]}"}
            except Exception as e:
                elapsed_ms = round((time.time() - start_time) * 1000)
                return {"status": "error", "latency_ms": elapsed_ms, "message": f"Ollama Connection Failed ({ollama_url}): Ensure Ollama is running."}

    return {"status": "error", "latency_ms": 0, "message": f"Unknown provider: {provider}"}


@app.get("/api/stats")
async def get_stats():
    count = vector_indexer.count()
    tier, _ = adaptive_engine.get_corpus_tier()
    return {"total_chunks": count, "corpus_tier": tier}


DOCUMENTS_DIR = "./data/documents"
os.makedirs(DOCUMENTS_DIR, exist_ok=True)


@app.get("/api/documents")
async def list_documents():
    if not os.path.exists(DOCUMENTS_DIR):
        return []

    all_chunks = vector_indexer.get_all_chunks()
    chunk_counts = {}
    for c in all_chunks:
        meta = c.get("metadata", {}) or {}
        src = str(meta.get("source", ""))
        if src:
            base_name = os.path.basename(src)
            chunk_counts[base_name] = chunk_counts.get(base_name, 0) + 1

    docs = []
    for fname in os.listdir(DOCUMENTS_DIR):
        fpath = os.path.join(DOCUMENTS_DIR, fname)
        if os.path.isfile(fpath):
            stat = os.stat(fpath)
            base_f = os.path.basename(fname)
            cnt = chunk_counts.get(fname, chunk_counts.get(base_f, 0))
            docs.append({
                "filename": fname,
                "size_bytes": stat.st_size,
                "chunk_count": cnt,
                "modified_at": stat.st_mtime
            })
    docs.sort(key=lambda x: x["modified_at"], reverse=True)
    return docs


def _document_path(filename: str) -> str:
    if not filename or filename in {".", ".."} or "/" in filename or "\\" in filename or "\x00" in filename:
        raise ValueError("Invalid document filename.")
    return os.path.join(DOCUMENTS_DIR, filename)


@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    if _upload_lock.locked():
        raise HTTPException(409, "Wait for the current upload to finish.")
    try:
        fpath = _document_path(filename)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if os.path.exists(fpath):
        try:
            os.remove(fpath)
        except Exception as e:
            logger.warning(f"Could not remove document file '{filename}': {e}")

    vector_indexer.delete_by_source(filename)
    all_remaining = vector_indexer.get_all_chunks()
    bm25_engine.index_chunks(all_remaining)

    tier, total = adaptive_engine.get_corpus_tier()
    return {
        "message": f"Successfully deleted '{filename}' and purged its vector chunks.",
        "total_chunks": total,
        "corpus_tier": tier
    }


@app.post("/api/clear")
async def clear_index():
    if _upload_lock.locked():
        raise HTTPException(409, "Wait for the current upload to finish.")
    vector_indexer.clear()
    bm25_engine.index_chunks([])
    if os.path.exists(DOCUMENTS_DIR):
        for fname in os.listdir(DOCUMENTS_DIR):
            fpath = os.path.join(DOCUMENTS_DIR, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except Exception:
                    pass
    return {"message": "Corpus index and uploaded files successfully cleared."}


_upload_lock = asyncio.Lock()
chunking_status: dict[str, Any] = {
    "active": False,
    "total_chunks": 0,
    "corpus_tier": "Nano",
    "files": []
}


@app.get("/api/upload/status")
async def get_upload_status():
    return chunking_status


@app.post("/api/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    async with _upload_lock:
        try:
            with tempfile.TemporaryDirectory(dir=os.path.dirname(DOCUMENTS_DIR)) as staging:
                return await _process_upload(files, staging)
        finally:
            chunking_status["active"] = False


async def _process_upload(files: list[UploadFile], staging: str):
    initial_tier, initial_chunks = adaptive_engine.get_corpus_tier()

    file_items = [
        {"filename": f.filename, "status": "Queued", "percent": 0, "chunks": 0}
        for f in files
    ]

    chunking_status.update({
        "active": True,
        "total_chunks": initial_chunks,
        "corpus_tier": initial_tier,
        "files": file_items
    })

    chunker = SemanticChunker(chunk_size=350, chunk_overlap=40)
    total_indexed_chunks = 0
    successful_files = 0
    errors = []

    BATCH_SIZE = 20

    for idx, file in enumerate(files):
        trace = TelemetryLogger()
        file_items[idx]["status"] = "Saving..."
        file_items[idx]["percent"] = 15

        try:
            with trace.stage("Stage upload"):
                destination = _document_path(file.filename)
                if os.path.lexists(destination):
                    raise ValueError("Already uploaded. Rename it or delete the existing document first.")
                file_path = os.path.join(staging, file.filename)
                with open(file_path, "wb") as buffer:
                    await asyncio.to_thread(shutil.copyfileobj, file.file, buffer)

            file_items[idx]["status"] = "Parsing / OCR..."
            file_items[idx]["percent"] = 40

            with trace.stage("Parsing and OCR") as stage:
                parsed_pages = await asyncio.to_thread(parse_file, file_path, file.filename)
                ocr_pages = sum(bool(page["metadata"].get("ocr")) for page in parsed_pages)
                stage.update(pages=len(parsed_pages), ocr_pages=ocr_pages,
                             details=f"{len(parsed_pages)} pages with text, {ocr_pages} via OCR")
            with trace.stage("Chunking") as stage:
                file_chunks = chunker.chunk_documents(parsed_pages)

                if not file_chunks:
                    raise ValueError("No indexable text found.")

                stage.update(chunks=len(file_chunks), details=f"{len(file_chunks)} chunks")
            file_items[idx]["chunks"] = len(file_chunks)
            file_items[idx]["status"] = f"Embedding {len(file_chunks)} chunks..."
            file_items[idx]["percent"] = 60

            with trace.stage("Document embeddings") as stage:
                file_embeddings = []
                chunk_texts = [c["content"] for c in file_chunks]

                for i in range(0, len(chunk_texts), BATCH_SIZE):
                    batch_texts = chunk_texts[i:i + BATCH_SIZE]
                    try:
                        batch_embs = await adaptive_engine.model_router.generate_embeddings(batch_texts)
                    except Exception as exc:
                        raise RuntimeError(f"Embedding batch failed. {exc}") from exc
                    file_embeddings.extend(batch_embs)

                    processed = min(i + BATCH_SIZE, len(chunk_texts))
                    emb_percent = int(60 + (processed / len(chunk_texts)) * 35)
                    file_items[idx]["percent"] = emb_percent
                    file_items[idx]["status"] = f"Embedding ({processed}/{len(chunk_texts)} chunks)"

                if len(file_embeddings) != len(file_chunks):
                    raise RuntimeError(
                        f"Embedding generation incomplete ({len(file_embeddings)}/{len(file_chunks)} embeddings generated). "
                        f"Please check your API key or active embedding provider settings."
                    )

                stage.update(dimensions=len(file_embeddings[0]), vectors=len(file_embeddings))
            with trace.stage("Index and commit"):
                vector_indexer.add_chunks(file_chunks, embeddings=file_embeddings)
                try:
                    os.replace(file_path, destination)
                except OSError:
                    vector_indexer.delete_by_source(file.filename)
                    raise

            total_indexed_chunks += len(file_chunks)
            successful_files += 1
            file_items[idx]["percent"] = 100
            file_items[idx]["status"] = "Indexed"

            current_tier, current_chunks = adaptive_engine.get_corpus_tier()
            chunking_status["total_chunks"] = current_chunks
            chunking_status["corpus_tier"] = current_tier

        except Exception as file_err:
            trace.failure(file_err)
            logger.error(f"Error processing file '{file.filename}': {file_err}")
            errors.append(f"{file.filename}: {str(file_err)}")
            file_items[idx]["status"] = "Error"
            file_items[idx]["percent"] = 100

        finally:
            file_items[idx]["telemetry"] = trace.get_waterfall()

    if successful_files > 0:
        all_existing = vector_indexer.get_all_chunks()
        bm25_engine.index_chunks(all_existing)

    final_tier, final_chunks = adaptive_engine.get_corpus_tier()

    msg = f"Successfully processed {successful_files}/{len(files)} files ({total_indexed_chunks} chunks)."
    if errors:
        msg += f" (Skipped {len(errors)} files due to errors)."

    chunking_status["total_chunks"] = final_chunks
    chunking_status["corpus_tier"] = final_tier

    return {
        "message": msg,
        "total_chunks": final_chunks,
        "corpus_tier": final_tier,
        "files": file_items,
        "errors": errors
    }


class CreateChatRequest(BaseModel):
    title: Optional[str] = None


@app.get("/api/chats")
async def list_chats():
    return chat_mgr.list_chats()


@app.post("/api/chats")
async def create_chat(req: Optional[CreateChatRequest] = None):
    title = req.title if req else None
    return chat_mgr.create_chat(title=title)


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str):
    chat = chat_mgr.get_chat(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return chat


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str):
    success = chat_mgr.delete_chat(chat_id)
    if not success:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return {"message": "Chat session deleted successfully"}


def _history(req):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty.")
    if not req.chat_id:
        return []
    chat = chat_mgr.get_chat(req.chat_id)
    if chat is None:
        raise HTTPException(404, "Chat not found.")
    return list(chat["messages"])


def _save_answer(req, result):
    if not req.chat_id or chat_mgr.get_chat(req.chat_id) is None:
        return
    chat_mgr.add_messages(req.chat_id, {"id": uuid4().hex, "role": "user", "content": req.query}, {
        "id": uuid4().hex, "role": "assistant", "content": result["answer"],
        **{k: result[k] for k in ("contexts", "telemetry", "metrics", "model", "provider")}
    })


def query_error(trace, exc):
    if isinstance(exc, OSError):
        return JSONResponse(status_code=500, content={
            "detail": "Storage error. Check available disk space and write permissions.",
            "telemetry": trace.failure(exc)})
    upstream = isinstance(exc, (RuntimeError, httpx.HTTPError))
    details = str(exc) if isinstance(exc, RuntimeError) else "Query failed. Check the execution breakdown."
    return JSONResponse(status_code=502 if upstream else 500,
                        content={"detail": details, "telemetry": trace.failure(exc)})


@app.post("/api/query")
async def query_rag(req: QueryRequest):
    history = _history(req)
    trace = TelemetryLogger()
    try:
        result = await adaptive_engine.execute_rag_pipeline(req.query, chat_history=history, telemetry=trace)
        _save_answer(req, result)
    except Exception as exc:
        return query_error(trace, exc)
    return result


@app.post("/api/query/stream")
async def query_rag_stream(req: QueryRequest):
    history = _history(req)
    return StreamingResponse(
        adaptive_engine.execute_rag_stream(req.query, history, lambda result: _save_answer(req, result)),
        media_type="text/event-stream"
    )


static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read().replace("{{VERSION}}", VERSION))
    return HTMLResponse(content="<h1>Ultimate RAG System Dashboard</h1>")
