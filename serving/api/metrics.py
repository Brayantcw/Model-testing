"""
Prometheus metrics for A/B test instrumentation.

All metrics are labeled by model version so Grafana can compare v1 vs v2.
"""

from prometheus_client import Counter, Histogram, Gauge, Summary

# ── Request counters ─────────────────────────────────────────────────────────

REQUESTS_TOTAL = Counter(
    "ab_test_requests_total",
    "Total prediction requests",
    labelnames=["version", "status"],  # status: success | error
)

CORRECT_PREDICTIONS = Counter(
    "ab_test_correct_predictions_total",
    "Correct predictions (requires ground-truth label in request)",
    labelnames=["version", "true_label", "predicted_label"],
)

# ── Latency histogram ────────────────────────────────────────────────────────

PREDICTION_LATENCY = Histogram(
    "ab_test_prediction_duration_seconds",
    "Model inference latency",
    labelnames=["version"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

# ── Confidence score ─────────────────────────────────────────────────────────

CONFIDENCE_SUMMARY = Summary(
    "ab_test_confidence_score",
    "Prediction confidence (max class probability)",
    labelnames=["version"],
)

# ── Traffic gauge (updated periodically) ─────────────────────────────────────

TRAFFIC_WEIGHT = Gauge(
    "ab_test_traffic_weight",
    "Configured traffic weight for this model version (0-1)",
    labelnames=["version"],
)


def record_prediction(version: str, latency: float, confidence: float, status: str = "success"):
    REQUESTS_TOTAL.labels(version=version, status=status).inc()
    PREDICTION_LATENCY.labels(version=version).observe(latency)
    CONFIDENCE_SUMMARY.labels(version=version).observe(confidence)


def record_ground_truth(version: str, true_label: str, predicted_label: str):
    CORRECT_PREDICTIONS.labels(
        version=version,
        true_label=true_label,
        predicted_label=predicted_label,
    ).inc()


def set_traffic_weights(v1_weight: float, v2_weight: float):
    TRAFFIC_WEIGHT.labels(version="v1").set(v1_weight)
    TRAFFIC_WEIGHT.labels(version="v2").set(v2_weight)
