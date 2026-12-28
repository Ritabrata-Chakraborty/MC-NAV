#!/usr/bin/env bash
# Start one detached training run in Docker on the lab. The same command resumes it.
# Usage: scripts/launch.sh NAME [train.py options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="$ROOT/results/iter-3"
name="${1:?usage: launch.sh NAME [options]}"
shift
cd "$ROOT"
mkdir -p "$RUNS/logs"
if docker ps --format '{{.Names}}' | grep -qx "mcnav-iter3-$name"; then
    echo "mcnav-iter3-$name is already running" >&2
    exit 1
fi
NAME="mcnav-iter3-$name" CPUS="${CPUS:-6}" MEMORY="${MEMORY:-16g}" setsid nohup \
    scripts/docker_run.sh python -u -m src.learn.train "$name" "$@" \
    >> "$RUNS/logs/$name.log" 2>&1 < /dev/null &
echo "started mcnav-iter3-$name, log $RUNS/logs/$name.log"
