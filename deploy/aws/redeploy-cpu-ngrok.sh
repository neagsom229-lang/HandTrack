#!/usr/bin/env bash
set -euo pipefail

# Redeploy Retrolens CPU container on EC2 (ngrok fronted).
# Usage (on EC2):
#   sudo bash deploy/aws/redeploy-cpu-ngrok.sh /tmp/retrolens.tar.gz
# Expects /opt/retrolens/.env to already exist with required secrets.

TARBALL="${1:-/tmp/retrolens.tar.gz}"
APP_DIR="${APP_DIR:-/opt/retrolens}"
SERVICE="${SERVICE:-retrolens-cpu}"
PROFILE="${PROFILE:-cpu}"
HEALTH_PORT="${HEALTH_PORT:-8001}"   # docker-compose cpu profile maps 8001:8000

if [[ ! -f "$APP_DIR/.env" ]]; then
  echo "FAIL: $APP_DIR/.env missing; refusing to deploy" >&2
  exit 1
fi
if [[ ! -f "$TARBALL" ]]; then
  echo "FAIL: tarball not found: $TARBALL" >&2
  exit 1
fi

echo "== Extracting =="
tar -xzf "$TARBALL" -C "$APP_DIR" --exclude='.env'

echo "== Building =="
cd "$APP_DIR"
if ! docker compose --profile "$PROFILE" up -d --build "$SERVICE"; then
  echo "Compose build failed; retrying with DOCKER_BUILDKIT=0 (buildx < 0.17 workaround)"
  DOCKER_BUILDKIT=0 docker compose --profile "$PROFILE" up -d --build "$SERVICE"
fi

echo "== Health =="
for i in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${HEALTH_PORT}/health" >/tmp/retrolens-health.json; then
    cat /tmp/retrolens-health.json
    echo
    echo "PASS: container healthy on :${HEALTH_PORT}"
    break
  fi
  sleep 2
  if [[ "$i" == "30" ]]; then
    echo "FAIL: health check did not pass on :${HEALTH_PORT}" >&2
    docker compose --profile "$PROFILE" ps || true
    exit 1
  fi
done

echo "== Ngrok check =="
if systemctl cat ngrok.service >/dev/null 2>&1; then
  if grep -q -- " ${HEALTH_PORT}" /etc/systemd/system/ngrok.service; then
    echo "PASS: ngrok.service forwards to ${HEALTH_PORT}"
  else
    echo "WARN: ngrok.service does not reference ${HEALTH_PORT}; check /etc/systemd/system/ngrok.service" >&2
  fi
  systemctl is-active --quiet ngrok.service && echo "ngrok.service active" || echo "WARN: ngrok.service not active" >&2
else
  echo "WARN: ngrok.service not found; verify external tunnel manually" >&2
fi
