"""
A/B Testing Model Serving API

Endpoints:
  POST /predict          — Routes to v1 or v2 based on traffic weights
  POST /predict/v1       — Always routes to model v1
  POST /predict/v2       — Always routes to model v2
  GET  /metrics          — Prometheus metrics (scraped by Prometheus)
  GET  /ab/stats         — Current A/B routing stats (JSON)
  PUT  /ab/weights       — Update traffic split at runtime
  GET  /health           — Liveness probe
  GET  /ready            — Readiness probe (models loaded)
"""

import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# Add project root to path so we can import model wrappers
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from serving.api.ab_router import ABRouter, RouterConfig
from serving.api.metrics import (
    record_prediction,
    record_ground_truth,
    set_traffic_weights,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Global state ─────────────────────────────────────────────────────────────

models: dict = {}
router: ABRouter = ABRouter()


# ── Lifespan (startup/shutdown) ───────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading models...")
    try:
        from models.model_v1.model import ModelV1
        from models.model_v2.model import ModelV2
        models["v1"] = ModelV1()
        models["v2"] = ModelV2()
        logger.info("Both models loaded successfully")
    except FileNotFoundError:
        logger.warning(
            "Model artifacts not found. Run `python models/train.py` first. "
            "Starting with mock models for local development."
        )
        models["v1"] = _MockModel("v1", "Logistic Regression")
        models["v2"] = _MockModel("v2", "Random Forest")

    # Initialize Prometheus traffic weight gauges
    cfg = router.config
    set_traffic_weights(cfg.v1_weight, cfg.v2_weight)

    yield

    logger.info("Shutting down")
    models.clear()


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Model A/B Testing API",
    description="Serves two model versions with configurable traffic splitting",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────

class PredictRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="[sepal_length, sepal_width, petal_length, petal_width]",
        examples=[[5.1, 3.5, 1.4, 0.2]],
    )
    true_label: Optional[str] = Field(
        None,
        description="Ground-truth label (optional, enables accuracy tracking)",
    )

    @model_validator(mode="after")
    def validate_features(self):
        for v in self.features:
            if not (0.0 <= v <= 30.0):
                raise ValueError(f"Feature value {v} out of expected range [0, 30]")
        return self


class PredictResponse(BaseModel):
    version: str
    algorithm: str
    label: str
    label_index: int
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


class WeightUpdate(BaseModel):
    v1_weight: float = Field(..., ge=0.0, le=1.0)
    v2_weight: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def must_sum_to_one(self):
        if abs(self.v1_weight + self.v2_weight - 1.0) > 1e-6:
            raise ValueError("v1_weight + v2_weight must equal 1.0")
        return self


# ── Prediction helper ─────────────────────────────────────────────────────────

def _run_prediction(version: str, req: PredictRequest) -> PredictResponse:
    model = models.get(version)
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model {version} not available")

    t0 = time.perf_counter()
    try:
        result = model.predict(req.features)
        status = "success"
    except Exception as exc:
        record_prediction(version, time.perf_counter() - t0, 0.0, status="error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency = time.perf_counter() - t0
    record_prediction(version, latency, result["confidence"])
    router.increment(version)

    if req.true_label:
        record_ground_truth(version, req.true_label, result["label"])

    return PredictResponse(
        **result,
        latency_ms=round(latency * 1000, 2),
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(
    req: PredictRequest,
    request: Request,
    x_model_version: Optional[str] = Header(None),
    x_session_id: Optional[str] = Header(None),
):
    """Route to v1 or v2 based on traffic weights (or override headers)."""
    headers = {}
    if x_model_version:
        headers["X-Model-Version"] = x_model_version
    if x_session_id:
        headers["X-Session-ID"] = x_session_id

    version = router.route(headers)
    return _run_prediction(version, req)


@app.post("/predict/v1", response_model=PredictResponse, tags=["Prediction"])
async def predict_v1(req: PredictRequest):
    """Always use model v1 (Logistic Regression)."""
    return _run_prediction("v1", req)


@app.post("/predict/v2", response_model=PredictResponse, tags=["Prediction"])
async def predict_v2(req: PredictRequest):
    """Always use model v2 (Random Forest)."""
    return _run_prediction("v2", req)


@app.get("/metrics", tags=["Observability"])
async def metrics():
    """Prometheus metrics endpoint — scrape this with Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/ab/stats", tags=["A/B Testing"])
async def ab_stats():
    """Current A/B routing configuration and request counts."""
    return router.get_stats()


@app.put("/ab/weights", tags=["A/B Testing"])
async def update_weights(update: WeightUpdate):
    """Update traffic split without restarting the server."""
    router.update_weights(update.v1_weight, update.v2_weight)
    set_traffic_weights(update.v1_weight, update.v2_weight)
    return {
        "message": "Traffic weights updated",
        "v1_weight": update.v1_weight,
        "v2_weight": update.v2_weight,
    }


@app.get("/health", tags=["Operations"])
async def health():
    return {"status": "ok"}


@app.get("/ready", tags=["Operations"])
async def ready():
    if len(models) < 2:
        raise HTTPException(status_code=503, detail="Models not yet loaded")
    return {"status": "ready", "models": list(models.keys())}


# ── Mock model for local dev without trained artifacts ────────────────────────

class _MockModel:
    def __init__(self, version: str, algorithm: str):
        self.version = version
        self.algorithm = algorithm
        self._classes = ["setosa", "versicolor", "virginica"]

    def predict(self, features: list[float]) -> dict:
        import random
        label_idx = random.randint(0, 2)
        probas = [random.random() for _ in range(3)]
        total = sum(probas)
        probas = [p / total for p in probas]
        return {
            "version": self.version,
            "algorithm": self.algorithm,
            "label": self._classes[label_idx],
            "label_index": label_idx,
            "confidence": probas[label_idx],
            "probabilities": {c: p for c, p in zip(self._classes, probas)},
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
