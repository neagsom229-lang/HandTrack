#!/usr/bin/env bash
# One-command bootstrap for a fresh Ubuntu 22.04/24.04 EC2 instance.
# Usage: sudo bash bootstrap.sh   (or with REPO_URL set to clone your fork)
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/retrolens}"
REPO_URL="${REPO_URL:-}"

echo "== Retrolens bootstrap =="
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends docker.io docker-compose-plugin curl git openssl ca-certificates
systemctl enable --now docker

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "GPU detected: installing NVIDIA container toolkit"
  distribution=$(. /etc/os-release; echo "$ID$VERSION_ID")
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg
  curl -fsSL "https://nvidia.github.io/libnvidia-container/${distribution}/nvidia-container-toolkit.list" \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://#' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -y
  apt-get install -y --no-install-recommends nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
  DOCKERFILE="Dockerfile"
else
  echo "No GPU detected: using CPU image"
  DOCKERFILE="Dockerfile.cpu"
fi

if [[ -n "$REPO_URL" ]]; then
  rm -rf "$APP_DIR"
  git clone "$REPO_URL" "$APP_DIR"
fi
[[ -f "$APP_DIR/requirements-server.txt" ]] || { echo "FAIL: app files missing in $APP_DIR"; exit 1; }
cd "$APP_DIR"

# Strong random secrets; never reuse defaults.
umask 077
{
  echo "API_KEY=$(openssl rand -hex 24)"
  echo "AUTH_PASSWORD=$(openssl rand -hex 24)"
  echo "TOKEN_SECRET=$(openssl rand -hex 32)"
  echo "CORS_ORIGINS="
} > .env
chmod 600 .env
echo "Generated .env with mode $(stat -c '%a' .env)"

echo "Building $DOCKERFILE ..."
docker build -f "$DOCKERFILE" -t retrolens:latest .
docker compose --env-file .env up -d

for attempt in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/tmp/retrolens-health.json 2>/dev/null; then
    echo "PASS: $(cat /tmp/retrolens-health.json)"
    echo "Open http://<elastic-ip>:8000/ and log in with AUTH_PASSWORD from $APP_DIR/.env"
    exit 0
  fi
  sleep 2
done

echo "FAIL: /health did not respond after 60s"
docker compose logs --tail=100
exit 1
