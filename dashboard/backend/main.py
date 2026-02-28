"""
Dashboard Backend — FastAPI metrics aggregator.

Aggregates A/B test stats from the serving API and provides
a clean JSON API for the frontend dashboard.

Endpoints:
  GET /api/stats       — Overall A/B test statistics
  GET /api/history     — Time-series prediction history (last N minutes)
  POST /api/predict    — Proxy predict + record to history
  GET /metrics         — Prometheus metrics
"""

import os
import time
import asyncio
import httpx
from collections import deque
from datetime import datetime, timezone
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response, FileResponse

# ── Config ─────────────────────────────────────────────────────────────────────

SERVING_API_URL = os.getenv("SERVING_API_URL", "http://localhost:8000")
HISTORY_WINDOW = int(os.getenv("HISTORY_WINDOW", "500"))   # max events to keep in memory

# ── In-memory history ──────────────────────────────────────────────────────────

_history_lock = Lock()
_history: deque = deque(maxlen=HISTORY_WINDOW)
_stats: dict = {
    "v1": {"requests": 0, "errors": 0, "latency_ms_sum": 0.0, "classes": {}},
    "v2": {"requests": 0, "errors": 0, "latency_ms_sum": 0.0, "classes": {}},
}

# ── FastAPI ────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="A/B Test Dashboard Backend",
    description="Aggregates metrics and proxies predictions for the monitoring dashboard",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    features: list[float]
    true_label: str | None = None
    force_version: str | None = None   # "v1" | "v2" | None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/api/predict")
async def proxy_predict(req: PredictRequest):
    """Forward prediction request to serving API and record in history."""
    headers = {}
    if req.force_version:
        headers["X-Model-Version"] = req.force_version

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.post(
                f"{SERVING_API_URL}/predict",
                json={"features": req.features, "true_label": req.true_label},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=e.response.status_code, detail=str(e))
        except httpx.RequestError as e:
            raise HTTPException(status_code=503, detail=f"Serving API unavailable: {e}")

    version = data["version"]
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": version,
        "label": data["label"],
        "confidence": data["confidence"],
        "latency_ms": data["latency_ms"],
        "true_label": req.true_label,
        "correct": (req.true_label == data["label"]) if req.true_label else None,
    }

    with _history_lock:
        _history.append(event)
        s = _stats[version]
        s["requests"] += 1
        s["latency_ms_sum"] += data["latency_ms"]
        s["classes"][data["label"]] = s["classes"].get(data["label"], 0) + 1

    return data


@app.get("/api/stats")
async def get_stats():
    """Aggregated A/B test statistics from in-memory history."""
    with _history_lock:
        stats_copy = {
            v: dict(s) for v, s in _stats.items()
        }
        history_copy = list(_history)

    result = {}
    for version, s in stats_copy.items():
        reqs = s["requests"]
        correct = sum(1 for e in history_copy if e["version"] == version and e.get("correct"))
        labeled = sum(1 for e in history_copy if e["version"] == version and e.get("correct") is not None)

        result[version] = {
            "requests": reqs,
            "errors": s["errors"],
            "avg_latency_ms": round(s["latency_ms_sum"] / reqs, 2) if reqs else 0,
            "traffic_share": reqs / max(sum(s2["requests"] for s2 in stats_copy.values()), 1),
            "accuracy": correct / labeled if labeled else None,
            "class_distribution": s["classes"],
        }

    # Fetch live router config from serving API
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{SERVING_API_URL}/ab/stats")
            result["router"] = r.json()
    except Exception:
        result["router"] = {"error": "serving API unreachable"}

    return result


@app.get("/api/history")
async def get_history(limit: int = 100):
    """Last N prediction events."""
    with _history_lock:
        events = list(_history)[-limit:]
    return {"events": events, "total": len(_history)}


@app.put("/api/weights")
async def update_weights(v1_weight: float, v2_weight: float):
    """Forward weight update to serving API."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            r = await client.put(
                f"{SERVING_API_URL}/ab/weights",
                json={"v1_weight": v1_weight, "v2_weight": v2_weight},
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            raise HTTPException(status_code=503, detail=str(e))


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
