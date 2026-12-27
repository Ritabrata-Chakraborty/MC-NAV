#!/usr/bin/env bash
# Train one method with several seeds at once on the lab, evaluating and drawing as they go.
# Everything keeps running after logout; the same command resumes stopped runs.
# STOP ends early but keeps the full curriculum, which a smaller UPDATES would shorten.
# Other settings (UPDATES, LR) need their own RESULTS folder, e.g. results/lr_2e-4.
# Usage: [STOP=500] [SHORT_ROUTE_SHARE=0.25] scripts/run_group.sh METHOD SEED...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_SEEDS=3  # one RTX A5000 gains nothing from more
SHORT_ROUTE_SHARE="${SHORT_ROUTE_SHARE:-}"
default_results=results/agile
[[ -z "$SHORT_ROUTE_SHARE" ]] || default_results=results/agile/short_routes
extra=()
if [[ "${HINDSIGHT:-0}" == 1 ]]; then
    default_results=results/agile/hindsight
    extra+=(--hindsight)
fi
[[ "${MIXED_DENSITIES:-0}" != 1 ]] || extra+=(--mixed-densities)
[[ -z "${DENSITY_RAMP_EPISODES:-}" ]] || extra+=(--density-ramp-episodes "$DENSITY_RAMP_EPISODES")
[[ -z "${EPISODES:-}" ]] || extra+=(--episodes "$EPISODES")
[[ -z "${INIT_CHECKPOINT:-}" ]] || extra+=(--init-checkpoint "$INIT_CHECKPOINT")
RESULTS="${RESULTS:-$default_results}"

(( $# >= 2 && $# <= MAX_SEEDS + 1 )) || { echo "Usage: $0 METHOD SEED [up to $MAX_SEEDS]" >&2; exit 2; }
method="$1"
[[ "$method" == mc_sum || "$method" == single ]] || { echo 'Use mc_sum or single.' >&2; exit 2; }
BASELINE="${BASELINE:-results/${method}_s0}"
shift
cd "$ROOT"
group="$(basename "$RESULTS")-"  # keeps runs with other settings apart
[[ "$RESULTS" == results ]] && group=""
[[ "$RESULTS" == results/agile/* ]] && group="agile-$group"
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
        --out "$RESULTS/${method}_s$seed" \
        ${UPDATES:+--updates "$UPDATES"} ${STOP:+--stop "$STOP"} \
        ${LR:+--lr "$LR"} ${SHORT_ROUTE_SHARE:+--short-route-share "$SHORT_ROUTE_SHARE"} "${extra[@]}"
done
eval_args=(--watch)
[[ -f "$BASELINE/run.json" ]] && eval_args+=(--baseline "$BASELINE")
[[ -n "${STOP:-}" ]] && eval_args+=(--until "$STOP")
start "eval_$method" python -m src.tests.evaluate "${runs[@]}" "${eval_args[@]}"
sleep 10  # a container refused by the disk check is missing here
docker ps --filter name=mcnav- --format '{{.Names}}: {{.Status}}'
