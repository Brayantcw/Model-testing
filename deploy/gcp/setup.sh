#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# GCP Cloud Run Deployment — Iris A/B Test API
#
# Deploys the FastAPI serving API to Cloud Run with two revisions (v1, v2)
# and uses Cloud Run traffic splitting for the A/B test.
#
# Prerequisites:
#   - gcloud CLI installed and authenticated (gcloud auth login)
#   - Docker installed
#   - GCP project with Cloud Run API enabled
#
# Usage:
#   chmod +x deploy/gcp/setup.sh
#   ./deploy/gcp/setup.sh
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Configuration ──────────────────────────────────────────────────────────────
PROJECT_ID="${GCP_PROJECT_ID:-your-gcp-project-id}"
REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="iris-ab-test-api"
REPO="gcr.io/${PROJECT_ID}"
IMAGE="${REPO}/${SERVICE_NAME}"

# Traffic split
V1_TRAFFIC="${V1_TRAFFIC:-70}"
V2_TRAFFIC="${V2_TRAFFIC:-30}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Iris A/B Test — GCP Cloud Run Deployment"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Project:  ${PROJECT_ID}"
echo "  Region:   ${REGION}"
echo "  Service:  ${SERVICE_NAME}"
echo "  Split:    v1=${V1_TRAFFIC}% | v2=${V2_TRAFFIC}%"
echo ""

# ── Step 1: Train models ───────────────────────────────────────────────────────
echo "▶ Step 1: Training models..."
cd "$(dirname "$0")/../.."
python models/train.py --version all
echo "  ✓ Models trained"

# ── Step 2: Configure GCP project ─────────────────────────────────────────────
echo "▶ Step 2: Configuring GCP..."
gcloud config set project "${PROJECT_ID}"
gcloud services enable \
  run.googleapis.com \
  containerregistry.googleapis.com \
  artifactregistry.googleapis.com \
  --project="${PROJECT_ID}"
echo "  ✓ APIs enabled"

# ── Step 3: Build and push container image ────────────────────────────────────
echo "▶ Step 3: Building Docker image..."
docker build \
  -f serving/api/Dockerfile \
  -t "${IMAGE}:latest" \
  -t "${IMAGE}:v1" \
  .
echo "  ✓ Image built: ${IMAGE}"

echo "▶ Step 4: Pushing to Container Registry..."
gcloud auth configure-docker --quiet
docker push "${IMAGE}:v1"
echo "  ✓ Image pushed"

# ── Step 5: Deploy v1 (stable baseline) ───────────────────────────────────────
echo "▶ Step 5: Deploying v1 (Logistic Regression)..."
gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE}:v1" \
  --region="${REGION}" \
  --platform=managed \
  --allow-unauthenticated \
  --port=8000 \
  --memory=512Mi \
  --cpu=1 \
  --min-instances=0 \
  --max-instances=10 \
  --set-env-vars="MODEL_VERSION=v1,V1_WEIGHT=1.0,V2_WEIGHT=0.0" \
  --tag=v1 \
  --no-traffic \
  --project="${PROJECT_ID}"
echo "  ✓ v1 deployed (no traffic yet)"

# ── Step 6: Build and push v2 image ───────────────────────────────────────────
echo "▶ Step 6: Building v2 image..."
docker tag "${IMAGE}:latest" "${IMAGE}:v2"
docker push "${IMAGE}:v2"

gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE}:v2" \
  --region="${REGION}" \
  --platform=managed \
  --allow-unauthenticated \
  --port=8000 \
  --memory=1Gi \
  --cpu=2 \
  --min-instances=0 \
  --max-instances=10 \
  --set-env-vars="MODEL_VERSION=v2,V1_WEIGHT=0.0,V2_WEIGHT=1.0" \
  --tag=v2 \
  --no-traffic \
  --project="${PROJECT_ID}"
echo "  ✓ v2 deployed (no traffic yet)"

# ── Step 7: Set traffic split ──────────────────────────────────────────────────
echo "▶ Step 7: Setting traffic split ${V1_TRAFFIC}% v1 / ${V2_TRAFFIC}% v2..."
gcloud run services update-traffic "${SERVICE_NAME}" \
  --region="${REGION}" \
  --to-tags="v1=${V1_TRAFFIC},v2=${V2_TRAFFIC}" \
  --project="${PROJECT_ID}"

# ── Step 8: Get service URL ───────────────────────────────────────────────────
SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
  --region="${REGION}" \
  --format="value(status.url)" \
  --project="${PROJECT_ID}")

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ Deployment complete!"
echo ""
echo "  Service URL:  ${SERVICE_URL}"
echo "  v1 endpoint:  ${SERVICE_URL}--v1/predict"
echo "  v2 endpoint:  ${SERVICE_URL}--v2/predict"
echo "  A/B stats:    ${SERVICE_URL}/ab/stats"
echo "  Metrics:      ${SERVICE_URL}/metrics"
echo ""
echo "  Test it:"
echo "  curl -X POST ${SERVICE_URL}/predict \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"features\": [5.1, 3.5, 1.4, 0.2]}'"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Optional: Deploy dashboard backend ────────────────────────────────────────
read -p "▶ Deploy dashboard backend? [y/N] " DEPLOY_DASH
if [[ "${DEPLOY_DASH}" =~ ^[Yy]$ ]]; then
  docker build \
    -f dashboard/backend/Dockerfile \
    -t "${REPO}/iris-dashboard:latest" \
    .
  docker push "${REPO}/iris-dashboard:latest"

  gcloud run deploy "iris-ab-dashboard" \
    --image="${REPO}/iris-dashboard:latest" \
    --region="${REGION}" \
    --platform=managed \
    --allow-unauthenticated \
    --port=8001 \
    --set-env-vars="SERVING_API_URL=${SERVICE_URL}" \
    --project="${PROJECT_ID}"

  DASH_URL=$(gcloud run services describe "iris-ab-dashboard" \
    --region="${REGION}" --format="value(status.url)")
  echo "  Dashboard backend: ${DASH_URL}"
  echo "  Update dashboard/frontend/app.js BACKEND_URL to: ${DASH_URL}"
fi
