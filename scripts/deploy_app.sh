#!/usr/bin/env bash
# Deploy Streamlit frontend & agent service to Cloud Run
set -euo pipefail

REGION="${REGION:-us-east1}"
SERVICE_NAME="${SERVICE_NAME:-a4i-telehealth-ms}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../app" && pwd)"

echo "==> Deploying ${SERVICE_NAME} to Cloud Run (${REGION})..."
gcloud run deploy "${SERVICE_NAME}" \
  --source "${APP_DIR}" \
  --region "${REGION}" \
  --allow-unauthenticated \
  --quiet

echo "==> Deployment complete!"
gcloud run services describe "${SERVICE_NAME}" --region "${REGION}" --format="value(status.url)"
