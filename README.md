# Model A/B Testing with KubeFlow & KServe

A production-grade demo showcasing **A/B testing for ML models** using:
- **KServe** for canary traffic splitting on Kubernetes
- **KubeFlow Pipelines v2** for orchestrated training & deployment
- **Prometheus + Grafana** for metrics and dashboards
- **FastAPI** for model serving with built-in Prometheus instrumentation
- **GCP Cloud Run** + **Vercel** for cloud deployment

---

## Architecture Overview

```
                        ┌─────────────────────────────────────────┐
                        │           Client Requests                │
                        └──────────────────┬──────────────────────┘
                                           │
                        ┌──────────────────▼──────────────────────┐
                        │         Ingress / Load Balancer          │
                        └──────────┬────────────────┬─────────────┘
                                   │                │
                              70% traffic      30% traffic
                                   │                │
                    ┌──────────────▼───┐   ┌────────▼──────────────┐
                    │  Model v1        │   │  Model v2              │
                    │  (Logistic Reg.) │   │  (Random Forest)       │
                    │  /v1/predict     │   │  /v2/predict           │
                    └──────────────────┘   └────────────────────────┘
                                   │                │
                        ┌──────────▼────────────────▼─────────────┐
                        │         Prometheus Metrics               │
                        │  - predictions_total{version, label}     │
                        │  - prediction_latency_seconds{version}   │
                        │  - ab_test_accuracy{version}             │
                        └──────────────────┬──────────────────────┘
                                           │
                        ┌──────────────────▼──────────────────────┐
                        │         Grafana Dashboard                │
                        │  - Traffic split visualization           │
                        │  - Per-version accuracy comparison       │
                        │  - Latency percentiles (p50/p95/p99)     │
                        └─────────────────────────────────────────┘
```

---

## Project Structure

```
Model-testing/
├── models/                    # Model definitions & training
│   ├── train.py               # Train both model versions
│   ├── model_v1/              # Logistic Regression
│   │   ├── model.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   └── model_v2/              # Random Forest
│       ├── model.py
│       ├── requirements.txt
│       └── Dockerfile
├── serving/                   # Model serving
│   ├── api/                   # FastAPI server (both models + A/B routing)
│   │   ├── main.py
│   │   ├── metrics.py         # Prometheus instrumentation
│   │   ├── ab_router.py       # Weighted traffic splitting
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   └── kserve/                # KServe InferenceService configs
│       ├── inference-v1.yaml
│       ├── inference-v2-canary.yaml
│       └── inference-graph.yaml
├── pipeline/                  # KubeFlow Pipelines v2
│   ├── kubeflow_pipeline.py   # Pipeline definition
│   └── components/            # Reusable pipeline components
│       ├── train_component.py
│       └── evaluate_component.py
├── dashboard/                 # A/B test monitoring UI
│   ├── backend/               # FastAPI metrics aggregator
│   │   ├── main.py
│   │   └── requirements.txt
│   └── frontend/              # HTML/JS dashboard (deployable to Vercel)
│       ├── index.html
│       ├── app.js
│       └── vercel.json
├── monitoring/                # Observability stack
│   ├── prometheus/
│   │   ├── prometheus-config.yaml
│   │   └── service-monitor.yaml
│   └── grafana/
│       ├── dashboard.json     # Pre-built A/B test dashboard
│       └── datasource.yaml
└── deploy/                    # Deployment configs
    ├── gcp/                   # GCP Cloud Run
    │   ├── setup.sh
    │   └── cloud-run.yaml
    └── kubernetes/            # Kubernetes + KServe
        ├── namespace.yaml
        ├── kserve/
        │   ├── inference-v1.yaml
        │   └── inference-v2-canary.yaml
        └── monitoring/
            ├── prometheus.yaml
            └── grafana.yaml
```

---

## The A/B Test

| Version | Algorithm | Traffic Share | Purpose |
|---------|-----------|---------------|---------|
| v1 | Logistic Regression | 70% | Stable baseline |
| v2 | Random Forest | 30% | Challenger model |

**Dataset**: [Iris](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html) — 4 features, 3 classes, well-understood benchmark.

---

## Deployment Options

### Option 1: GCP Cloud Run + Vercel

```
Vercel (Dashboard UI) → GCP Cloud Run (FastAPI with A/B routing) → Models
```

- Serverless, no K8s needed
- Cloud Run handles traffic splitting via revisions
- Vercel hosts the monitoring dashboard
- Cost-effective for demos

**Quick deploy:**
```bash
cd deploy/gcp
chmod +x setup.sh
./setup.sh
```

### Option 2: KubeFlow on Kubernetes (GKE)

```
KubeFlow Pipelines → KServe InferenceService → Prometheus → Grafana
```

- Full MLOps platform
- KServe canary rollout with `canaryTrafficPercent: 30`
- Grafana dashboards with Prometheus metrics
- Production-grade for enterprise

**Quick deploy:**
```bash
# Install KubeFlow on GKE
cd deploy/kubernetes
kubectl apply -f namespace.yaml
kubectl apply -f kserve/
kubectl apply -f monitoring/
```

---

## Key Metrics Tracked

```
# Traffic distribution
ab_test_requests_total{version="v1|v2", status="success|error"}

# Model accuracy (simulated ground truth)
ab_test_correct_predictions_total{version="v1|v2", true_label, predicted_label}

# Latency
ab_test_prediction_duration_seconds{version="v1|v2"}  # histogram

# Business metric (example)
ab_test_confidence_score{version="v1|v2"}  # prediction confidence
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- Docker
- `kubectl` + a Kubernetes cluster (for K8s option)
- GCP account + `gcloud` CLI (for GCP option)

### Run Locally

```bash
# 1. Install dependencies
pip install -r serving/api/requirements.txt

# 2. Train models
python models/train.py

# 3. Start serving API
cd serving/api
uvicorn main:app --reload --port 8000

# 4. Start dashboard backend
cd dashboard/backend
uvicorn main:app --reload --port 8001

# 5. Open dashboard
open dashboard/frontend/index.html
```

### Test the A/B endpoint

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'

# Force model version via header
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-Model-Version: v2" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'

# Simulate 100 requests for A/B distribution
python scripts/simulate_traffic.py --requests 100
```

---

## KubeFlow Pipeline

```bash
# Install KubeFlow Pipelines SDK
pip install kfp==2.9.0

# Compile pipeline
cd pipeline
python kubeflow_pipeline.py

# Upload to KubeFlow UI
kfp pipeline upload ab-test-pipeline.yaml \
  --endpoint http://<kubeflow-host>/pipeline
```

---

## Monitoring

### Grafana Dashboard
Import `monitoring/grafana/dashboard.json` into your Grafana instance.

**Panels included:**
- Traffic split (pie chart)
- Request rate per version (time series)
- Accuracy comparison (stat panels)
- Latency heatmap (p50/p95/p99)
- Prediction distribution (bar chart)

### Prometheus Queries

```promql
# Traffic split ratio
rate(ab_test_requests_total[5m])

# Accuracy per version
rate(ab_test_correct_predictions_total[5m]) / rate(ab_test_requests_total[5m])

# p95 latency
histogram_quantile(0.95, rate(ab_test_prediction_duration_seconds_bucket[5m]))
```

---

## References

- [KServe Canary Rollout](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary)
- [KubeFlow Pipelines v2 Docs](https://www.kubeflow.org/docs/components/pipelines/)
- [KubeFlow on GKE](https://www.kubeflow.org/docs/distributions/gke/)
- [Prometheus Python Client](https://github.com/prometheus/client_python)
- [GCP Cloud Run Traffic Splitting](https://cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration)
