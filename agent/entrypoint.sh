#!/usr/bin/env bash
# Start-up script for the agent container (docker compose run --rm agent).
# Prepares Hermes for this project, then runs the given command (default: hermes).
set -euo pipefail

CONFIG="${HERMES_HOME:-/root/.hermes}/config.yaml"

# The project folder comes from your computer, so git sees a different owner.
git config --global --add safe.directory /workspace

# Each run starts from the project's container settings (model, approvals).
mkdir -p "$(dirname "$CONFIG")"
cp /workspace/agent/hermes-config.docker.yaml "$CONFIG"

# Load the repo's own skills (/debug-pipeline, /add-model).
hermes skills trust /workspace >/dev/null 2>&1 \
    || echo "agent: warning: could not trust the project skills"

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    echo "agent: OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
    echo "agent: without it, only a local Ollama model (/model egt309-coder --provider ollama) can work."
fi

exec "$@"
