import os
import time
from contextlib import contextmanager
from uuid import uuid4
from typing import Any

# Disable Opik cloud background logging if no API key or custom URL is configured
# (prevents console 'OPIK: Unauthorized 401' log spam)
if not os.getenv("OPIK_API_KEY") and not os.getenv("OPIK_URL_OVERRIDE"):
    os.environ["OPIK_TRACKING_ACTIVE"] = "false"

try:
    from opik import track, Opik
except ImportError:
    def track(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda fn: fn
    Opik = None


class TelemetryLogger:
    """One request, monotonic timings. Never store prompts, documents or provider error bodies."""

    def __init__(self, query_id: str = ""):
        self.query_id = query_id or uuid4().hex
        self.start_time = time.perf_counter()
        self.spans: list[dict[str, Any]] = []
        self.settings = {}

    def log_span(self, name, duration_ms, details="", *, status="ok", **counts):
        elapsed = (time.perf_counter() - self.start_time) * 1000
        self.spans.append({"name": name, "start_ms": round(max(0, elapsed-duration_ms), 3),
                           "duration_ms": round(duration_ms, 3), "status": status,
                           "details": details, **counts})

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        info = {}
        try:
            yield info
        except Exception as exc:
            info.update(status="error", details=type(exc).__name__)
            raise
        finally:
            self.log_span(name, (time.perf_counter()-start)*1000, **info)

    def get_waterfall(self):
        states = {s["status"] for s in self.spans}
        return {"query_id": self.query_id, "settings": dict(self.settings),
                "status": "error" if "error" in states else "fallback" if "fallback" in states else "ok",
                "total_latency_ms": round((time.perf_counter()-self.start_time)*1000, 3),
                "spans": [dict(s) for s in self.spans]}

    def failure(self, exc):
        if not self.spans or self.spans[-1]["status"] != "error":
            self.log_span("Request failed", 0, type(exc).__name__, status="error")
        return self.get_waterfall()
