#!/usr/bin/env bash
# Usage: bash scripts/4-eval.sh [model-directory] [extra lerobot-rollout args...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-outputs/models/act-a1-obstacle-v4-ft}"
SCENE_ARGS=()
if (( $# > 0 )); then
    shift
else
    SCENE_ARGS=(--robot.egocentric_overhead=true --robot.goal_x=2.2
        --robot.obstacle_x=1.1 --robot.obstacle_y=-0.14 --duration=30)
fi

cd "$ROOT"
if [[ -d "$MODEL" ]]; then
    MODEL="$(cd "$MODEL" && pwd)"
fi

exec uv run --no-sync python -c 'import dog_sim.robot; from lerobot.scripts.lerobot_rollout import main; main()' \
    --strategy.type=base \
    --policy.path="$MODEL" \
    --robot.type=dog_sim \
    --task="Walk to point B" \
    --fps=30 \
    --robot.fps=30 \
    --duration=20 \
    --display_data=false \
    --robot.park_viewer=true \
    --robot.report_goal_result=true \
    --return_to_initial_position=false \
    "${SCENE_ARGS[@]}" \
    "$@"
