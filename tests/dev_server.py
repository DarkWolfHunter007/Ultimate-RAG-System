"""Local diagnostics server. Deliberately excluded from the runtime archive."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from ui import server
from analytics.telemetry_logger import Opik

app = FastAPI(lifespan=server.lifespan)


@app.get("/", response_class=HTMLResponse)
async def workspace():
    html = (await server.serve_index()).body.decode()
    link = '<a class="nav-tab" href="/diagnostics" target="_blank" rel="noopener">Diagnostics</a>'
    return html.replace("</nav>", link + "</nav>", 1)


@app.post("/api/retrieve")
async def retrieve(req: server.QueryRequest):
    server._history(req)
    trace = server.TelemetryLogger()
    try:
        contexts, _, telemetry, tier, total = await server.adaptive_engine._prepare_rag_context(
            req.query, telemetry=trace)
    except Exception as exc:
        return server.query_error(trace, exc)
    return {"contexts": contexts, "telemetry": telemetry.get_waterfall(),
            "corpus_tier": tier, "total_chunks": total}


@app.get("/diagnostics", response_class=HTMLResponse)
def diagnostics():
    if Opik is None:
        status = "Opik package absent"
    elif os.getenv("OPIK_TRACKING_ACTIVE", "").lower() in {"false", "0"}:
        status = "Opik disabled"
    else:
        status = "Opik configured, delivery unverified"
    html = Path(__file__).with_name("diagnostics.html").read_text(encoding="utf-8")
    return html.replace("{{opik_status}}", status)


app.mount("/", server.app)
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
