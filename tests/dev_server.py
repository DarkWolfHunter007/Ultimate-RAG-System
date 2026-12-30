"""Local diagnostics server. Deliberately excluded from the runtime archive."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from ui import server

app = FastAPI(lifespan=server.lifespan)


@app.post("/api/retrieve")
async def retrieve(req: server.QueryRequest):
    server._history(req)
    try:
        contexts, _, telemetry, tier, total = await server.adaptive_engine._prepare_rag_context(req.query)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {"contexts": contexts, "telemetry": telemetry.get_waterfall(),
            "corpus_tier": tier, "total_chunks": total}


@app.get("/diagnostics", response_class=HTMLResponse)
def diagnostics():
    return Path(__file__).with_name("diagnostics.html").read_text(encoding="utf-8")


app.mount("/", server.app)
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
