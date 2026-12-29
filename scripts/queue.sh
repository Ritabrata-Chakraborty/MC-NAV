#!/usr/bin/env bash
# Run one phase of the study in a detached Docker container on the lab. The same command continues it.
# Usage: scripts/queue.sh no_her|her|follow_up [--seeds 3]        Stop with: docker stop mcnav-queue
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
phase="${1:?usage: queue.sh no_her|her|follow_up [--seeds 3]}"
shift
cd "$ROOT"
mkdir -p results/logs
if docker ps --format '{{.Names}}' | grep -qx mcnav-queue; then
    echo "mcnav-queue is already running" >&2
    exit 1
fi
NAME=mcnav-queue CPUS="${CPUS:-8}" MEMORY="${MEMORY:-24g}" setsid nohup \
    scripts/docker_run.sh python -u -m src.study.stages "$phase" "$@" \
    >> "results/logs/queue_$phase.log" 2>&1 < /dev/null &
echo "started mcnav-queue, log results/logs/queue_$phase.log"
