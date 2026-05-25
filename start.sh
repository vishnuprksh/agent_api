#!/usr/bin/env bash
set -e

# Load .env if present (local dev); on Render, env vars are set via dashboard
if [ -f .env ]; then
    source .env
fi

mkdir -p "${SANDBOX_BASE_DIR:-/tmp/agent_sandboxes}"

echo "Starting Agent API on port ${PORT:-8000}..."
exec uvicorn main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}" \
    --workers "${WORKERS:-1}"
