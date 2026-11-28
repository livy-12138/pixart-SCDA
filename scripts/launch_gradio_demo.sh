#!/usr/bin/env bash
# Launch the interactive TP-SCDA / radius-gated comparison demo.
#
#   bash scripts/launch_gradio_demo.sh [port]
#
# Override the environment activation script with PIXART_ENV_ACTIVATE.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ACTIVATE="${PIXART_ENV_ACTIVATE:-/root/private_data/pixart-dcu/activate.sh}"
PORT="${1:-${DEMO_PORT:-15432}}"

if [[ -f "$ENV_ACTIVATE" ]]; then
    # shellcheck disable=SC1090
    source "$ENV_ACTIVATE"
else
    echo "[warn] ${ENV_ACTIVATE} not found; using the current Python environment" >&2
fi

cd "$REPO_ROOT"
echo "Launching Gradio demo on 0.0.0.0:${PORT}"
DEMO_PORT="${PORT}" exec python -u app/app_compare.py
