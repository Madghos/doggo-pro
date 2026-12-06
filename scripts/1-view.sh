#!/usr/bin/env bash
# Open the scene in the interactive MuJoCo viewer.
#
# Usage:
#   bash scripts/1-view.sh
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ "$(uname)" = "Darwin" ]; then
    exec uv run mjpython -m dog_sim.viewer
fi

exec uv run python -m dog_sim.viewer
