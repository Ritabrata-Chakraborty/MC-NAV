#!/usr/bin/env bash
# Train one method with several seeds at once on the lab, evaluating and drawing as they go.
# Everything keeps running after logout; the same command resumes stopped runs.
# STOP ends early but keeps the full curriculum, which a smaller UPDATES would shorten.
# Other settings (UPDATES, LR) need their own RESULTS folder, e.g. results/lr_2e-4.
# Usage: [REWARD_PRESET=agile] [STOP=500] [RESULTS=results] scripts/run_group.sh METHOD SEED...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_SEEDS=3  # one RTX A5000 gains nothing from more
REWARD_PRESET="${REWARD_PRESET:-legacy}"
default_results=results
[[ "$REWARD_PRESET" == legacy ]] || default_results="results/$REWARD_PRESET"
RESULTS="${RESULTS:-$default_results}"

(( $# >= 2 && $# <= MAX_SEEDS + 1 )) || { echo "Usage: $0 METHOD SEED [up to $MAX_SEEDS]" >&2; exit 2; }
method="$1"
shift
cd "$ROOT"
group="$(basename "$RESULTS")-"  # keeps runs with other settings apart
[[ "$RESULTS" == results ]] && group=""
mkdir -p "$RESULTS/logs"

start() {  # NAME CMD...: one detached container, logging to $RESULTS/logs/NAME.log
    local name="$1"
    shift
    local container="mcnav-$group$name"
    if docker ps --format '{{.Names}}' | grep -qx "$container"; then
        echo "$container is already running" >&2
        return
    fi
    NAME="$container" CPUS=8 MEMORY=16g setsid nohup scripts/docker_run.sh "$@" \
        >> "$RESULTS/logs/$name.log" 2>&1 < /dev/null &
    echo "started $container, log $RESULTS/logs/$name.log"
}

runs=()
for seed in "$@"; do
    runs+=("$RESULTS/${method}_s$seed")
    start "${method}_s$seed" python -m src.learn.train --method "$method" --seed "$seed" \
        --out "$RESULTS/${method}_s$seed" --reward-preset "$REWARD_PRESET" \
        ${UPDATES:+--updates "$UPDATES"} ${STOP:+--stop "$STOP"} \
        ${LR:+--lr "$LR"}
done
start "eval_$method" python -m src.tests.evaluate "${runs[@]}" --watch
sleep 10  # a container refused by the disk check is missing here
docker ps --filter name=mcnav- --format '{{.Names}}: {{.Status}}'
