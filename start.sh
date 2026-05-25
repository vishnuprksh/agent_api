#!/usr/bin/env bash
set -e

if [ ! -f .env ]; then
    echo "ERROR: .env file not found. Copy .env.example to .env and fill in your values."
    exit 1
fi

source .env

echo "Installing dependencies..."
pip install -r requirements.txt

mkdir -p "${SANDBOX_BASE_DIR:-/tmp/agent_sandboxes}"

echo "Starting Agent API on port ${PORT:-8000}..."
exec uvicorn main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}" \
    --workers "${WORKERS:-1}"
